# SPDX-License-Identifier: Apache-2.0
# distutils: language=c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Native event loop for the isolated single-replica capacity measurement."""

from collections import OrderedDict
from heapq import heappop, heappush

from libcpp.vector cimport vector
from libcpp.algorithm cimport sort
from libc.math cimport INFINITY, ceil
from areal.elastic.replay.objective import EpisodeRecord
from areal.elastic.modeling.cost.rollout import memory_per_rank


cdef struct Row:
    int input_tokens, output_tokens, cached, prefilled, generated, slot
    int episode, turn
    double offered_at, first, done
    long long finish_round


cdef struct Part:
    int row, query
    bint prefill, emits


cdef struct Costs:
    double compute, compute_slope, memory, memory_slope
    long long cap


cdef class CapacityReplica:
    cdef vector[Row] rows
    cdef vector[int] admitted, waiting
    cdef vector[vector[Part]] flights
    cdef vector[double] duration
    cdef vector[Costs] costs
    cdef vector[char] cost_ready
    cdef int cursor, pp, max_seq, budget, chunk, next_at
    cdef long long capacity, reserved, kv, decode_round
    cdef double tick, now
    cdef double pf_tok_comp, pf_emit_comp, pf_pair_comp
    cdef double pf_w_mem, pf_kv_mem, pf_seq_mem, pf_act_mem
    cdef double pf_net_tok, pf_fixed
    cdef object cfg, model
    cdef vector[Row] done_rows
    cdef int probe_n, good, failures_left, required, decoding
    cdef vector[double] intercepts, slopes
    cdef vector[int] prefilling
    cdef bint uniform_probe
    cdef double ttft, tpot

    def __init__(self, cfg, model):
        self.cfg, self.model = cfg, model
        self.max_seq = cfg.max_batch_sequences
        self.pp = cfg.pp
        self.budget = cfg.max_batch_tokens
        self.chunk = (
            -1
            if cfg.prefill_chunk_tokens is None
            else min(cfg.prefill_chunk_tokens, cfg.max_batch_tokens)
        )
        self.capacity = cfg.kv_capacity_tokens
        self.tick = INFINITY
        self.flights.resize(self.pp)
        self.duration.resize(self.pp)
        self.costs.resize(self.max_seq + 1)
        self.cost_ready.resize(self.max_seq + 1)
        # Precompute exact iteration_cost roofline constants once per replica (zero Python callbacks in hot loop)
        m, h, r, tp, pp = model.model, model.hardware, model.rates, cfg.tp, cfg.pp
        dense_tflops = h.bf16_tflops * 1e12 * r.dense
        attn_tflops = h.bf16_tflops * 1e12 * r.attention
        hbm_bw = h.hbm_gbps * 1e9 * r.hbm
        pair_flops = m.attention_flops_per_pair(m.layers)
        self.pf_tok_comp = (
            2.0 * m.layers * (m.attention_parameters_per_layer + m.mlp_parameters_per_layer) / tp / dense_tflops
            + m.recurrent_flops_per_token / tp / attn_tflops
        )
        self.pf_emit_comp = 2.0 * m.head_parameters / tp / dense_tflops
        self.pf_pair_comp = pair_flops / tp / attn_tflops
        weights, kv_width = memory_per_rank(m, cfg)
        w_bytes = (
            m.total_parameters * cfg.weight_bytes / tp
            if pp == 1 and tp <= m.kv_heads
            else weights * pp
        )
        state_bytes = m.state_bytes_per_sequence(tp, pp)
        self.pf_w_mem = w_bytes / hbm_bw
        self.pf_kv_mem = kv_width * pp / hbm_bw
        self.pf_seq_mem = 2.0 * state_bytes * pp / hbm_bw
        self.pf_act_mem = m.layers * m.hidden_size * cfg.weight_bytes * 24.0 / tp / hbm_bw
        net_tok = 0.0
        net_lat = 0.0
        tok_bytes = m.hidden_size * cfg.weight_bytes
        if tp > 1:
            remote = tp > h.gpus_per_node
            bw = (h.inter_node_gbps if remote else h.intra_node_gbps) * 1e9 * r.network
            lat = (h.inter_latency_us if remote else h.intra_latency_us) * 1e-6
            net_tok += m.layers * r.collectives_per_layer * (2.0 * (tp - 1) / tp * tok_bytes / bw)
            net_lat += m.layers * r.collectives_per_layer * ((tp - 1) * lat)
        if pp > 1:
            remote = tp * pp > h.gpus_per_node
            bw = (h.inter_node_gbps if remote else h.intra_node_gbps) * 1e9 * r.network
            lat = (h.inter_latency_us if remote else h.intra_latency_us) * 1e-6
            net_tok += (pp - 1) * (tok_bytes / tp / bw)
            net_lat += (pp - 1) * lat
        self.pf_net_tok = net_tok
        self.pf_fixed = net_lat + m.layers * r.launch_seconds

    cdef Costs decode_cost(self, int width):
        cdef Costs cost
        if not self.cost_ready[width]:
            compute, memory, cap = self.model.decode_cost_lines(self.cfg, width)
            cost.compute, cost.compute_slope = compute
            cost.memory, cost.memory_slope = memory
            cost.cap = cap
            self.costs[width] = cost
            self.cost_ready[width] = True
        return self.costs[width]

    cdef void append(self, episodes):
        cdef Row r
        for e in episodes:
            r.input_tokens = e["input_tokens"]
            r.output_tokens = e["output_tokens"]
            r.offered_at = max(self.now, e["available_at"])
            r.slot = -1
            r.cached = r.prefilled = min(e.get("cached_tokens", 0), r.input_tokens - 1)
            r.generated = 0
            r.done = r.first = -1.0
            self.rows.push_back(r)

    cdef void admit(self):
        cdef size_t i
        cdef int k, n = 0
        cdef long long need
        if self.uniform_probe and (
            <int>self.admitted.size() >= self.max_seq or
            self.reserved + self.rows[0].input_tokens + self.rows[0].output_tokens - 1 > self.capacity
        ):
            return
        for i in range(self.waiting.size()):
            k = self.waiting[i]
            need = self.rows[k].input_tokens + self.rows[k].output_tokens - 1
            if (
                <int>self.admitted.size() < self.max_seq
                and self.reserved + need <= self.capacity
            ):
                self.reserved += need
                self.kv += self.rows[k].cached
                self.admitted.push_back(k)
            else:
                self.waiting[n] = k
                n += 1
        self.waiting.resize(n)

    cdef int finish(self, double now):
        cdef Part part
        cdef size_t i
        cdef int k, n, done_count = 0
        if self.uniform_probe:
            # All decodes advance together. Only completing rows need a Part.
            self.decode_round += 1
            self.kv += self.decoding
            n = 0
            while n < self.decoding:
                k = self.admitted[n]
                if self.rows[k].finish_round != self.decode_round:
                    break
                self.rows[k].generated = self.rows[k].output_tokens - 1
                self.flights[0].push_back(Part(k, 0, False, True))
                n += 1
            self.decoding -= n
        for part in self.flights[self.cursor]:
            k = part.row
            self.kv += part.query
            if part.prefill:
                self.rows[k].prefilled += part.query
                if not part.emits:
                    self.rows[k].slot = -1
            if part.emits:
                if self.rows[k].generated == 0:
                    self.rows[k].first = now
                    if self.uniform_probe and self.rows[k].output_tokens > 1:
                        self.rows[k].finish_round = self.decode_round + self.rows[k].output_tokens - 1
                        self.decoding += 1
                    if self.probe_n <= k < 5 * self.probe_n and now - self.rows[k].offered_at > self.ttft:
                        self.failures_left -= 1
                self.rows[k].generated += 1
                if self.rows[k].generated == self.rows[k].output_tokens:
                    self.rows[k].done = now
                    self.reserved -= (
                        self.rows[k].input_tokens + self.rows[k].output_tokens - 1
                    )
                    self.kv -= self.rows[k].prefilled + self.rows[k].generated - 1
                    self.done_rows.push_back(self.rows[k])
                    done_count += 1
                    if (self.probe_n <= k < 5 * self.probe_n
                            and self.rows[k].first - self.rows[k].offered_at <= self.ttft):
                        if (self.rows[k].output_tokens <= 1 or
                                (now - self.rows[k].first) / (self.rows[k].output_tokens - 1) <= self.tpot):
                            self.good += 1
                        else:
                            self.failures_left -= 1
        self.flights[self.cursor].clear()
        self.duration[self.cursor] = 0.0
        if done_count:
            n = 0
            for i in range(self.admitted.size()):
                k = self.admitted[i]
                if self.rows[k].done < 0:
                    self.admitted[n] = k
                    n += 1
            self.admitted.resize(n)
        return done_count

    cdef void admit_row(self, Row r, long long need):
        cdef int idx = <int>self.rows.size()
        self.rows.push_back(r)
        self.reserved += need
        self.kv += r.cached
        self.admitted.push_back(idx)

    cdef void launch(self, double now):
        cdef int slot = self.cursor, k, i, space, chunk_row = -1, n
        cdef vector[int] decode, fresh, extra
        cdef Row r
        cdef Part part
        cdef Costs cost
        cdef long long ctx, pf_tokens = 0, pf_ctx = 0, q_len, c_len
        cdef int pf_emitted = 0
        cdef double duration = 0., avg, pf_pairs = 0., pf_comp, pf_mem
        cdef int room = max(1, self.max_seq // self.pp)
        cdef int budget = self.budget, prefill = self.chunk
        self.prefilling.clear()
        ctx = self.kv if self.uniform_probe else 0
        for i in range(self.decoding, <int>self.admitted.size()):
            k = self.admitted[i]
            r = self.rows[k]
            if self.uniform_probe:
                ctx -= r.prefilled
                self.prefilling.push_back(k)
                continue
            if self.pp > 1 and r.slot != slot:
                if r.slot < 0:
                    if r.prefilled > r.cached:
                        if chunk_row < 0:
                            chunk_row = k
                    elif <int>extra.size() < room:
                        extra.push_back(k)
                continue
            if self.pp > 1:
                room -= 1
            if r.generated:
                decode.push_back(k)
            elif r.prefilled > r.cached:
                self.prefilling.push_back(k)
            else:
                fresh.push_back(k)
        if self.pp > 1:
            if chunk_row >= 0:
                self.prefilling.push_back(chunk_row)
                room -= 1
            for i in range(min(room, <int>extra.size())):
                fresh.push_back(extra[i])
            if self.prefilling.size() + fresh.size() > 0:
                decode.clear()
        sort(decode.begin(), decode.end())
        part.prefill = False
        part.emits = True
        part.query = 1
        for k in decode:
            if self.chunk < 0 and not budget:
                break
            part.row = k
            self.flights[slot].push_back(part)
            ctx += self.rows[k].prefilled + self.rows[k].generated - 1
            if self.chunk < 0:
                budget -= 1
        if self.pp == 1:
            # PP=1 prefill ordering only uses request order.
            for k in fresh:
                self.prefilling.push_back(k)
            fresh.clear()
        sort(self.prefilling.begin(), self.prefilling.end())
        sort(fresh.begin(), fresh.end())
        for k in fresh:
            self.prefilling.push_back(k)
        part.prefill = True
        for k in self.prefilling:
            space = prefill if self.chunk >= 0 else budget
            if not space:
                break
            part.row = k
            part.query = min(space, self.rows[k].input_tokens - self.rows[k].prefilled)
            part.emits = (
                part.query == self.rows[k].input_tokens - self.rows[k].prefilled
            )
            self.flights[slot].push_back(part)
            self.rows[k].slot = slot
            if self.chunk >= 0:
                prefill -= part.query
            else:
                budget -= part.query
        n = self.flights[slot].size() + self.decoding
        if n:
            if n > self.decoding and self.flights[slot].back().prefill:
                # Each grouped decode contributes one query and ctx_i + 1 pairs.
                pf_tokens = pf_emitted = self.decoding
                pf_ctx = ctx if self.uniform_probe else 0
                pf_pairs = pf_ctx + self.decoding
                for part in self.flights[slot]:
                    r = self.rows[part.row]
                    c_len = r.prefilled if part.prefill else (r.prefilled + r.generated - 1)
                    q_len = part.query
                    pf_tokens += q_len
                    pf_ctx += c_len
                    if part.emits:
                        pf_emitted += 1
                    pf_pairs += (<double>q_len) * (<double>c_len) + 0.5 * (<double>q_len) * (<double>(q_len + 1))
                if self.kv + pf_tokens > self.capacity:
                    raise ValueError("Prefill exceeds static KV budget")
                pf_comp = (
                    pf_tokens * self.pf_tok_comp
                    + pf_emitted * self.pf_emit_comp
                    + pf_pairs * self.pf_pair_comp
                )
                pf_mem = (
                    self.pf_w_mem
                    + (pf_ctx + pf_tokens) * self.pf_kv_mem
                    + n * self.pf_seq_mem
                    + pf_tokens * self.pf_act_mem
                )
                duration = max(pf_comp, pf_mem) + pf_tokens * self.pf_net_tok + self.pf_fixed
            else:
                cost = self.decode_cost(n)
                if self.kv > cost.cap:
                    raise ValueError("Decode exceeds static KV budget")
                avg = (<double>ctx) / n
                duration = max(
                    cost.compute + cost.compute_slope * avg,
                    cost.memory + cost.memory_slope * avg,
                )
            self.duration[slot] = duration / self.pp
        self.cursor = (slot + 1) % self.pp
        duration = 0.0
        for i in range(self.pp):
            duration = max(duration, self.duration[i])
        if duration <= 0:
            raise ValueError("No schedulable microbatch")
        self.tick = now + duration

    cdef void skip_decode_rounds(self, double boundary):
        cdef int pp = self.pp, i, j, s, n, max_rounds = 2147483647, active_rows = self.decoding
        cdef int lo, hi, mid, slotcap = max(1, self.max_seq // pp)
        cdef long long kv = self.kv, ctx
        cdef double old_tick, base, slope, step, compute, memory, first_round = 0., next_round = 0., round_slope = 0., elapsed
        cdef double winner, winner_slope, other, other_slope
        cdef Costs cost
        cdef Part part
        if self.cursor != 0 or self.tick >= boundary or self.tick == INFINITY:
            return
        # One round finishes the in-flight batch in each slot and relaunches
        # it. Skip only if arrivals, membership and all batch types are stable.
        for s in range(pp):
            active_rows += self.flights[s].size()
            for part in self.flights[s]:
                if part.prefill:
                    return
        if not active_rows:
            return
        if active_rows != <int>self.admitted.size():
            if pp == 1:
                return
            for s in range(pp):
                if <int>self.flights[s].size() < slotcap:
                    return
            for i in self.admitted:
                if self.rows[i].slot < 0 and self.rows[i].prefilled > self.rows[i].cached:
                    return
        self.intercepts.assign(pp, 0.)
        self.slopes.assign(pp, 0.)
        for s in range(pp):
            n = self.flights[s].size() + self.decoding
            if not n:
                continue
            ctx = 0
            if self.decoding:
                ctx = self.kv + n
                max_rounds = self.rows[self.admitted[0]].finish_round - self.decode_round - 1
            for part in self.flights[s]:
                i = part.row
                ctx += self.rows[i].prefilled + self.rows[i].generated
                max_rounds = min(
                    max_rounds, self.rows[i].output_tokens - self.rows[i].generated - 1
                )
            if max_rounds < 2:
                return
            kv += n
            cost = self.decode_cost(n)
            if kv > cost.cap:
                return
            max_rounds = min(<long long>max_rounds, 1 + (cost.cap - kv) // active_rows)
            step = (<double>ctx) / n
            compute = cost.compute + cost.compute_slope * step
            memory = cost.memory + cost.memory_slope * step
            if compute > memory or (compute == memory and cost.compute_slope >= cost.memory_slope):
                base = compute
                slope = cost.compute_slope
                other = memory
                other_slope = cost.memory_slope
            else:
                base = memory
                slope = cost.memory_slope
                other = compute
                other_slope = cost.compute_slope
            if other_slope > slope:
                max_rounds = <int>min(
                    <double>max_rounds,
                    max(1.0, ceil((base - other) / (other_slope - slope))),
                )
            self.intercepts[s] = base / pp
            self.slopes[s] = slope / pp
        if max_rounds < 2:
            return
        # First rotation can contain pre-existing flight durations. Thereafter
        # each tick is the maximum of affine flight times. Stop before a
        # different flight (or roofline branch above) can become the maximum.
        for s in range(pp):
            old_tick = 0.0
            winner = 0.0
            winner_slope = 0.0
            for j in range(pp):
                old_tick = max(old_tick, self.intercepts[j] if j <= s else self.duration[j])
                step = self.intercepts[j] + self.slopes[j] if j <= s else self.intercepts[j]
                if step > winner or (step == winner and self.slopes[j] > winner_slope):
                    winner = step
                    winner_slope = self.slopes[j]
            first_round += old_tick
            next_round += winner
            round_slope += winner_slope
            for j in range(pp):
                if self.slopes[j] > winner_slope:
                    step = self.intercepts[j] + self.slopes[j] if j <= s else self.intercepts[j]
                    max_rounds = <int>min(
                        <double>max_rounds,
                        1.0 + max(1.0, ceil((winner - step) / (self.slopes[j] - winner_slope))),
                    )
        if self.tick + first_round >= boundary - 1e-9:
            return
        lo = 1
        hi = max_rounds
        while lo < hi:
            mid = lo + (hi - lo + 1) // 2
            step = mid - 1
            elapsed = first_round + step * next_round + step * (step - 1) * round_slope / 2.0
            if self.tick + elapsed >= boundary - 1e-9:
                hi = mid - 1
            else:
                lo = mid
        step = lo - 1
        self.tick += first_round + step * next_round + step * (step - 1) * round_slope / 2.0
        for s in range(pp):
            self.duration[s] = self.intercepts[s] + self.slopes[s] * step
            for part in self.flights[s]:
                self.rows[part.row].generated += lo
        self.kv += (<long long>lo) * active_rows
        self.decode_round += lo

    cdef void run(self, double until):
        cdef double arrival, t
        cdef bint dirty
        while self.now < until:
            arrival = (
                self.rows[self.next_at].offered_at
                if self.next_at < <int>self.rows.size()
                else INFINITY
            )
            self.skip_decode_rounds(min(arrival, until))
            t = min(arrival, self.tick)
            # Early success needs all five queue checkpoints, including ties.
            if t > until or (self.probe_n and self.good >= self.required
                             and t > self.rows[5 * self.probe_n].offered_at):
                break
            self.now = t
            dirty = False
            while (
                self.next_at < <int>self.rows.size()
                and self.rows[self.next_at].offered_at <= t + 1e-12
            ):
                self.waiting.push_back(self.next_at)
                self.next_at += 1
                dirty = True
            if self.tick <= t + 1e-12:
                dirty = (self.finish(t) > 0) or dirty
                if self.failures_left < 0:
                    return
                self.tick = INFINITY
            if dirty:
                self.admit()
            if self.tick == INFINITY and self.admitted.size():
                self.launch(t)
        self.now = until

    def episode_pass_ratio(self, stream, int width, double ttft, double tpot, bint kv_cache):
        """Run the normal admission and token kernels with a closed loop of sessions."""
        cdef int first = 2 * width, end = len(stream), issued = width
        cdef int pending = end - first, calls = 0, good = 0, serial = width
        cdef int i, n, eid, turn, begin
        cdef long long reserved, idle_tokens = 0, previous
        cdef double arrival, t
        cdef Row r
        cdef list events = [(0., i, i, 0) for i in range(width)]
        idle = OrderedDict()
        while pending:
            arrival = events[0][0] if events else INFINITY
            self.skip_decode_rounds(arrival)
            t = min(arrival, self.tick)
            if t == INFINITY:
                return 0.
            n = 0
            if self.tick <= t + 1e-12:
                n = self.finish(t)
                self.tick = INFINITY
                for i in range(<int>self.done_rows.size() - n, <int>self.done_rows.size()):
                    r = self.done_rows[i]
                    eid, turn = r.episode, r.turn
                    if first <= eid < end:
                        calls += 1
                        if r.first - r.offered_at <= ttft and (
                            r.output_tokens == 1 or (t - r.first) / (r.output_tokens - 1) <= tpot
                        ):
                            good += 1
                    if kv_cache:
                        previous = r.input_tokens + r.output_tokens - 1
                        idle[eid] = previous
                        idle_tokens += previous
                    wait = stream[eid % end][turn].tool_seconds
                    if wait is not None:
                        heappush(events, (t + wait, serial, eid, turn + 1))
                    else:
                        pending -= first <= eid < end
                        if issued >= 16 * end and pending:
                            return 0.
                        heappush(events, (t, serial, issued, 0))
                        issued += 1
                    serial += 1
            while events and events[0][0] <= t + 1e-12:
                r.offered_at, _, r.episode, r.turn = heappop(events)
                shape = stream[r.episode % end][r.turn]
                r.input_tokens, r.output_tokens = shape.input_tokens, shape.output_tokens
                r.cached = r.prefilled = r.generated = 0
                r.slot = -1
                r.first = r.done = -1.
                self.waiting.push_back(<int>self.rows.size())
                self.rows.push_back(r)
            if self.waiting.size() and (n or arrival <= t + 1e-12):
                begin = <int>self.admitted.size()
                reserved = self.reserved
                self.admit()
                # Match replay's full KV reservation and eviction order on admission.
                if kv_cache:
                    for i in range(begin, <int>self.admitted.size()):
                        n = self.admitted[i]
                        r = self.rows[n]
                        previous = idle.pop(r.episode, 0)
                        idle_tokens -= previous
                        if previous:
                            turns = stream[r.episode % end]
                            hit = min(previous, r.input_tokens - 1, turns[r.turn].prefix_from(turns[r.turn - 1]))
                            self.rows[n].cached = self.rows[n].prefilled = hit
                            self.kv += hit
                        reserved += r.input_tokens + r.output_tokens - 1
                        while idle_tokens + reserved > self.capacity:
                            idle_tokens -= idle.popitem(last=False)[1]
            if self.tick == INFINITY and self.admitted.size():
                self.launch(t)
        return <double>good / calls

    def sample(self, episodes, until):
        """Measure emitted tokens (including unfinished calls) and queued calls."""
        cdef long long emitted = 0
        cdef size_t i
        self.append(episodes)
        self.run(until)
        for i in range(self.next_at):
            emitted += self.rows[i].generated
        return emitted, self.waiting.size()

    def passes_slo(self, episodes, double until, int n, double ttft, double tpot, int required):
        """Score by arrival index without turning each row into a Python record."""
        cdef int k, prev = 0, pending
        cdef size_t j = 0
        if n <= 0 or len(episodes) != 6 * n or self.rows.size():
            raise ValueError("Expected six fresh capacity probe blocks")
        self.probe_n, self.ttft, self.tpot, self.required = n, ttft, tpot, required
        self.failures_left = 4 * n - required
        self.append(episodes)
        # PP=1 with chunked prefill always decodes every active row. Equal
        # sizes preserve FIFO admission, first-token and completion order.
        self.uniform_probe = self.pp == 1 and self.chunk > 0
        for k in range(1, 6 * n):
            if (self.rows[k].input_tokens != self.rows[0].input_tokens or
                    self.rows[k].output_tokens != self.rows[0].output_tokens or
                    self.rows[k].cached != self.rows[0].cached):
                self.uniform_probe = False
                break
        self.run(until)
        if self.good < required:
            return False
        # done_rows is in completion order. Count all ties at each boundary.
        for k in range(n, 6 * n, n):
            while j < self.done_rows.size() and self.done_rows[j].done <= self.rows[k].offered_at:
                j += 1
            pending = k + 1 - <int>j
            if k > n and pending <= prev:
                return True
            prev = pending
        return False

    def __call__(self, episodes, until):
        return self.advance(episodes, until)

    def advance(self, episodes, until):
        """Append one ordered capacity-probe block and return its cumulative completions."""
        cdef Row row
        cdef size_t i
        self.append(episodes)
        self.run(until)
        completed = []
        for i in range(self.rows.size()):
            row = self.rows[i]
            if row.done >= 0:
                completed.append(EpisodeRecord(
                    str(i), "window", row.input_tokens, row.output_tokens,
                    row.offered_at, row.first, row.done,
                ))
        return completed


cdef class CapacityGroup:
    """Native multi-replica homogeneous routing kernel for _routed_within_slo."""

    cdef list replicas
    cdef vector[Row] arrivals
    cdef vector[int] waiting
    cdef vector[Row] completed
    cdef int next_at, active_global, shared_cap
    cdef bint is_shared
    cdef double now

    def __init__(self, cfg, model, int n_replicas, int shared_cap, bint is_shared):
        self.replicas = [CapacityReplica(cfg, model) for _ in range(n_replicas)]
        self.next_at = 0
        self.active_global = 0
        self.shared_cap = shared_cap
        self.is_shared = is_shared
        self.now = 0.0

    cdef void _route_waiting(self, double now):
        cdef size_t i
        cdef int k, r_idx, best_idx, n = 0, n_rep = len(self.replicas)
        cdef long long need, best_res, r_res
        cdef int best_act, r_act
        cdef CapacityReplica rep
        cdef Row r
        for i in range(self.waiting.size()):
            k = self.waiting[i]
            if self.is_shared and self.active_global >= self.shared_cap:
                self.waiting[n] = k
                n += 1
                continue
            r = self.arrivals[k]
            need = r.input_tokens + r.output_tokens - 1
            best_idx = -1
            best_res = 0
            best_act = 0
            for r_idx in range(n_rep):
                rep = <CapacityReplica>self.replicas[r_idx]
                r_act = <int>rep.admitted.size()
                if r_act >= rep.max_seq:
                    continue
                r_res = rep.reserved
                if r_res + need > rep.capacity:
                    continue
                if best_idx < 0 or r_res < best_res or (r_res == best_res and r_act < best_act):
                    best_idx = r_idx
                    best_res = r_res
                    best_act = r_act
            if best_idx >= 0:
                rep = <CapacityReplica>self.replicas[best_idx]
                rep.admit_row(r, need)
                self.active_global += 1
            else:
                self.waiting[n] = k
                n += 1
        self.waiting.resize(n)

    def check_within_slo(
        self,
        offsets,
        lengths,
        double rate,
        int warmup,
        int total,
        int allowed_failures,
        double ttft_slo,
        double tpot_slo,
        int cached_tokens=0,
    ):
        cdef int issued = 0, i, period, idx, n_off = len(offsets), n_len = len(lengths)
        cdef int n_rep = len(self.replicas), r_idx, finished, failures
        cdef int checked_idx = warmup, early_failures = 0
        cdef double at = 0.0, arrival, min_tick, t, boundary, ttft, tpot_v
        cdef Row row
        cdef CapacityReplica rep
        cdef bint dirty
        cdef list off_list = list(offsets)
        cdef list len_list = list(lengths)

        while True:
            for i in range(issued, issued + warmup):
                period = i // n_off
                idx = i - period * n_off
                at = (period + <double>off_list[idx]) * n_off / rate
                inp, out = len_list[i % n_len]
                row.input_tokens = inp
                row.output_tokens = out
                row.offered_at = max(self.now, at)
                row.slot = -1
                # KV hits occupy memory and contribute context, but need no prefill.
                row.cached = row.prefilled = min(cached_tokens, row.input_tokens - 1)
                row.generated = 0
                row.first = -1.0
                row.done = -1.0
                self.arrivals.push_back(row)
            issued += warmup

            while self.now < at:
                arrival = (
                    self.arrivals[self.next_at].offered_at
                    if self.next_at < <int>self.arrivals.size()
                    else INFINITY
                )
                boundary = min(arrival, at)
                min_tick = INFINITY
                for r_idx in range(n_rep):
                    rep = <CapacityReplica>self.replicas[r_idx]
                    rep.skip_decode_rounds(boundary)
                    if rep.tick < min_tick:
                        min_tick = rep.tick
                t = min(arrival, min_tick)
                if t > at:
                    break
                self.now = t
                dirty = False
                while (
                    self.next_at < <int>self.arrivals.size()
                    and self.arrivals[self.next_at].offered_at <= t + 1e-12
                ):
                    self.waiting.push_back(self.next_at)
                    self.next_at += 1
                    dirty = True
                for r_idx in range(n_rep):
                    rep = <CapacityReplica>self.replicas[r_idx]
                    if rep.tick <= t + 1e-12:
                        finished = rep.finish(t)
                        rep.tick = INFINITY
                        if finished > 0:
                            self.active_global -= finished
                            for i in range(<int>rep.done_rows.size()):
                                self.completed.push_back(rep.done_rows[i])
                            rep.done_rows.clear()
                            while (
                                checked_idx < <int>self.completed.size()
                                and checked_idx < warmup + total
                            ):
                                row = self.completed[checked_idx]
                                checked_idx += 1
                                ttft = row.first - row.offered_at
                                tpot_v = (
                                    (row.done - row.first) / (row.output_tokens - 1)
                                    if row.output_tokens > 1
                                    else 0.0
                                )
                                if ttft > ttft_slo + 1e-9 or tpot_v > tpot_slo + 1e-9:
                                    early_failures += 1
                                    if early_failures > allowed_failures:
                                        return False
                            if checked_idx >= warmup + total:
                                return True
                            dirty = True
                if dirty:
                    self._route_waiting(t)
                for r_idx in range(n_rep):
                    rep = <CapacityReplica>self.replicas[r_idx]
                    if rep.tick == INFINITY and rep.admitted.size():
                        rep.launch(t)
            self.now = at

            if <int>self.completed.size() > warmup:
                failures = 0
                idx = min(<int>self.completed.size(), warmup + total)
                for i in range(warmup, idx):
                    row = self.completed[i]
                    ttft = row.first - row.offered_at
                    tpot_v = (
                        (row.done - row.first) / (row.output_tokens - 1)
                        if row.output_tokens > 1
                        else 0.0
                    )
                    if ttft > ttft_slo + 1e-9 or tpot_v > tpot_slo + 1e-9:
                        failures += 1
                        if failures > allowed_failures:
                            return False
                if idx - warmup >= total:
                    return True

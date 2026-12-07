# SPDX-License-Identifier: Apache-2.0
# distutils: language=c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Native event loop for the isolated single-replica capacity measurement."""

from libcpp.vector cimport vector
from libcpp.algorithm cimport sort
from libc.math cimport INFINITY, ceil
from areal.elastic.replay.objective import EpisodeRecord
from areal.elastic.modeling.contracts import ServiceSlice


cdef struct Row:
    int input_tokens, output_tokens, prefilled, generated, slot
    double offered_at, first, done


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
    cdef long long capacity, reserved, kv
    cdef double tick, now
    cdef object cfg, model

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
            r.prefilled = r.generated = 0
            r.done = r.first = -1.0
            self.rows.push_back(r)

    cdef void admit(self):
        cdef size_t i
        cdef int k, n = 0
        cdef long long need
        for i in range(self.waiting.size()):
            k = self.waiting[i]
            need = self.rows[k].input_tokens + self.rows[k].output_tokens - 1
            if (
                <int>self.admitted.size() < self.max_seq
                and self.reserved + need <= self.capacity
            ):
                self.reserved += need
                self.admitted.push_back(k)
            else:
                self.waiting[n] = k
                n += 1
        self.waiting.resize(n)

    cdef bint finish(self, double now):
        cdef Part part
        cdef size_t i
        cdef int k, n
        cdef bint freed = False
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
                self.rows[k].generated += 1
                if self.rows[k].generated == self.rows[k].output_tokens:
                    self.rows[k].done = now
                    self.reserved -= (
                        self.rows[k].input_tokens + self.rows[k].output_tokens - 1
                    )
                    self.kv -= self.rows[k].prefilled + self.rows[k].generated - 1
                    freed = True
        self.flights[self.cursor].clear()
        self.duration[self.cursor] = 0.0
        if freed:
            n = 0
            for i in range(self.admitted.size()):
                k = self.admitted[i]
                if self.rows[k].done < 0:
                    self.admitted[n] = k
                    n += 1
            self.admitted.resize(n)
        return freed

    cdef void launch(self, double now):
        cdef int slot = self.cursor, k, i, space, chunk_row = -1, n
        cdef vector[int] decode, prefilling, fresh, extra
        cdef Row r
        cdef Part part
        cdef Costs cost
        cdef long long ctx = 0
        cdef double duration = 0., avg
        cdef int room = max(1, self.max_seq // self.pp)
        cdef int budget = self.budget, prefill = self.chunk
        for k in self.admitted:
            r = self.rows[k]
            if self.pp > 1 and r.slot != slot:
                if r.slot < 0:
                    if r.prefilled:
                        if chunk_row < 0:
                            chunk_row = k
                    elif <int>extra.size() < room:
                        extra.push_back(k)
                continue
            if self.pp > 1:
                room -= 1
            if r.generated:
                decode.push_back(k)
            elif r.prefilled:
                prefilling.push_back(k)
            else:
                fresh.push_back(k)
        if self.pp > 1:
            if chunk_row >= 0:
                prefilling.push_back(chunk_row)
                room -= 1
            for i in range(min(room, <int>extra.size())):
                fresh.push_back(extra[i])
            if prefilling.size() + fresh.size() > 0:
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
                prefilling.push_back(k)
            fresh.clear()
        sort(prefilling.begin(), prefilling.end())
        sort(fresh.begin(), fresh.end())
        for k in fresh:
            prefilling.push_back(k)
        part.prefill = True
        for k in prefilling:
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
        n = self.flights[slot].size()
        if n:
            if self.flights[slot][n - 1].prefill:
                slices = []
                for part in self.flights[slot]:
                    r = self.rows[part.row]
                    slices.append(
                        ServiceSlice(
                            "",
                            r.prefilled
                            if part.prefill
                            else r.prefilled + r.generated - 1,
                            part.query,
                            "prefill" if part.prefill else "decode",
                            bool(part.emits),
                        )
                    )
                duration = self.model.step_seconds(self.cfg, self.kv, tuple(slices))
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
        cdef int pp = self.pp, i, j, s, n, max_rounds = 2147483647, active_rows = 0
        cdef int lo, hi, mid, slotcap = max(1, self.max_seq // pp)
        cdef long long kv = self.kv, ctx
        cdef double old_tick, base, slope, step, compute, memory, first_round = 0., next_round = 0., round_slope = 0., elapsed
        cdef double winner, winner_slope, other, other_slope
        cdef vector[double] intercepts, slopes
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
                if self.rows[i].slot < 0 and self.rows[i].prefilled:
                    return
        intercepts.resize(pp)
        slopes.resize(pp)
        for s in range(pp):
            n = self.flights[s].size()
            if not n:
                continue
            ctx = 0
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
            intercepts[s] = base / pp
            slopes[s] = slope / pp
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
                old_tick = max(old_tick, intercepts[j] if j <= s else self.duration[j])
                step = intercepts[j] + slopes[j] if j <= s else intercepts[j]
                if step > winner or (step == winner and slopes[j] > winner_slope):
                    winner = step
                    winner_slope = slopes[j]
            first_round += old_tick
            next_round += winner
            round_slope += winner_slope
            for j in range(pp):
                if slopes[j] > winner_slope:
                    step = intercepts[j] + slopes[j] if j <= s else intercepts[j]
                    max_rounds = <int>min(
                        <double>max_rounds,
                        1.0 + max(1.0, ceil((winner - step) / (slopes[j] - winner_slope))),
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
            self.duration[s] = intercepts[s] + slopes[s] * step
            for part in self.flights[s]:
                self.rows[part.row].generated += lo
        self.kv += (<long long>lo) * active_rows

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
            if t > until:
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
                dirty = self.finish(t) or dirty
                self.tick = INFINITY
            if dirty:
                self.admit()
            if self.tick == INFINITY and self.admitted.size():
                self.launch(t)
        self.now = until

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

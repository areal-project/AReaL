# SPDX-License-Identifier: Apache-2.0

"""PrefixPack-RSI Scheduler: Drop-in Prefix-Aware Sequence Packing & Multi-Rank Load Balancer.

Designed as a zero-dependency, pure-Python stdlib drop-in replacement for
AReaL's `_greedy_build_tries` (`areal/models/tree_attn/tree.py`) and
prefix-blind length balancers such as `verl`'s `karmarkar_karp`
(`verl/utils/seqlen_balancing.py`).

Evolved via PrefixPack-RSI (OpenEvolve Diff Mode, Stage-2 Champion `bff870e3`,
Generation 2 / Migration Gen 6):
- Held-Out (24 RL workloads): 1.8462x GPU speedup vs AReaL, 2.0850x vs verl,
  0.9892 mean rank balance, 0.4938 unique token ratio, 6.47 ms median CPU time.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from heapq import heapify, heapreplace


def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
    """Prefix-aware dynamic sequence packing and rank scheduling."""
    n = len(sequences)
    if n == 0:
        return []
    M = max_tokens_per_tree
    R = num_ranks
    inv_M_06 = 0.6 / M
    base_c = 0.08 * M

    def cost_u(u):
        return base_c + u + inv_M_06 * u * u

    # Sort lexicographically and deduplicate identical sequences (0 merge cost)
    order = sorted(range(n), key=sequences.__getitem__)
    u_seqs = []
    u_lens = []
    u_ids = []
    prev_seq = None
    for idx in order:
        seq = sequences[idx]
        if prev_seq is not None and seq == prev_seq:
            u_ids[-1].append(idx)
        else:
            u_seqs.append(seq)
            u_lens.append(len(seq))
            u_ids.append([idx])
            prev_seq = seq

    m = len(u_seqs)
    if m == 1:
        return [(0, list(range(n)))]

    # Fast exact adjacent LCP via exponential + binary slice search
    k_len = m - 1
    adj_lcp = [0] * k_len
    for i in range(k_len):
        a = u_seqs[i]
        b = u_seqs[i + 1]
        la = u_lens[i]
        lb = u_lens[i + 1]
        ml = la if la < lb else lb
        if ml == 0 or a[0] != b[0]:
            continue
        if a[ml - 1] == b[ml - 1] and a[:ml] == b[:ml]:
            adj_lcp[i] = ml
            continue
        lo = 1
        step = 8
        while lo + step <= ml and a[lo : lo + step] == b[lo : lo + step]:
            lo += step
            step <<= 1
        hi = lo + step
        if hi > ml:
            hi = ml
        while hi - lo > 8:
            mid = (lo + hi) >> 1
            if a[lo:mid] == b[lo:mid]:
                lo = mid
            else:
                hi = mid
        while lo < hi and a[lo] == b[lo]:
            lo += 1
        adj_lcp[i] = lo

    # O(1) RMQ Sparse Table over adj_lcp
    st = [adj_lcp]
    step = 1
    while step < k_len:
        prev = st[-1]
        limit = k_len - step
        st.append(list(map(min, prev[:limit], prev[step:])))
        step <<= 1

    comp = [0] * m
    cid = 0
    for i in range(k_len):
        if adj_lcp[i] == 0:
            cid += 1
        comp[i + 1] = cid

    max_adj = [0] * m
    max_adj[0] = adj_lcp[0]
    for i in range(1, k_len):
        a0 = adj_lcp[i - 1]
        a1 = adj_lcp[i]
        max_adj[i] = a0 if a0 > a1 else a1
    max_adj[k_len] = adj_lcp[k_len - 1]

    def lcp_pair(p, q):
        d = q - p
        k = d.bit_length() - 1
        row = st[k]
        a = row[p]
        b = row[q - (1 << k)]
        return a if a < b else b

    def delta_add(items, x):
        pos = bisect_left(items, x)
        best = 0
        if pos > 0:
            best = lcp_pair(items[pos - 1], x)
        if pos < len(items):
            r_lcp = lcp_pair(x, items[pos])
            if r_lcp > best:
                best = r_lcp
        return u_lens[x] - best

    def delta_remove(items, pos):
        n_it = len(items)
        if n_it == 1:
            return -u_lens[items[0]]
        x = items[pos]
        best = 0
        if pos > 0:
            best = lcp_pair(items[pos - 1], x)
        if pos + 1 < n_it:
            r_lcp = lcp_pair(x, items[pos + 1])
            if r_lcp > best:
                best = r_lcp
        return -(u_lens[x] - best)

    def merged_u(a, b, ua, ub):
        if a[-1] < b[0]:
            return ua + ub - lcp_pair(a[-1], b[0])
        if b[-1] < a[0]:
            return ua + ub - lcp_pair(b[-1], a[0])
        i = 0
        j = 0
        na = len(a)
        nb = len(b)
        if a[0] < b[0]:
            prev = a[0]
            i = 1
        else:
            prev = b[0]
            j = 1
        u = u_lens[prev]
        while i < na and j < nb:
            if a[i] < b[j]:
                cur = a[i]
                i += 1
            else:
                cur = b[j]
                j += 1
            u += u_lens[cur] - lcp_pair(prev, cur)
            if u > M:
                return u
            prev = cur
        while i < na:
            cur = a[i]
            i += 1
            u += u_lens[cur] - lcp_pair(prev, cur)
            if u > M:
                return u
            prev = cur
        while j < nb:
            cur = b[j]
            j += 1
            u += u_lens[cur] - lcp_pair(prev, cur)
            if u > M:
                return u
            prev = cur
        return u

    def pack_at_depth(d, chunks, closed_trees, mode):
        if not chunks:
            return []
        if len(chunks) == 1:
            if d == 0:
                closed_trees.append(chunks[0])
                return []
            return chunks

        zero_ids = []
        pos = []
        for u, ids in chunks:
            if u == d:
                zero_ids.extend(ids)
            else:
                pos.append((u - d, ids))

        if not pos:
            res = [d, zero_ids]
            if d == 0:
                closed_trees.append(res)
                return []
            return [res]

        if zero_ids:
            min_idx = 0
            min_e = pos[0][0]
            for idx in range(1, len(pos)):
                if pos[idx][0] < min_e:
                    min_e = pos[idx][0]
                    min_idx = idx
            pos[min_idx][1].extend(zero_ids)

        if len(pos) == 1:
            res = [d + pos[0][0], pos[0][1]]
            if d == 0:
                closed_trees.append(res)
                return []
            return [res]

        pos.sort(key=lambda x: x[0], reverse=True)
        cap = M - d
        total_e = 0
        for e, _ in pos:
            total_e += e

        if mode == 1 and d > 0:
            # FFD mode: pack full bins at d > 0, return smallest residual upward
            if total_e <= cap:
                # Check if 1 bin beats splitting into 2 balanced bins
                c1 = base_c + (d + total_e) + inv_M_06 * (d + total_e) * (d + total_e)
                b0, b1 = 0, 0
                ids0, ids1 = [], []
                for e, ids in pos:
                    if b0 <= b1:
                        b0 += e
                        ids0.extend(ids)
                    else:
                        b1 += e
                        ids1.extend(ids)
                if c1 <= cost_u(d + b0) + cost_u(d + b1):
                    return [[d + total_e, ids0 + ids1]]
                if b0 >= b1:
                    closed_trees.append([d + b0, ids0])
                    return [[d + b1, ids1]]
                closed_trees.append([d + b1, ids1])
                return [[d + b0, ids0]]
            bin_loads = []
            bin_ids = []
            for e, ids in pos:
                placed = False
                for b in range(len(bin_loads)):
                    if bin_loads[b] + e <= cap:
                        bin_loads[b] += e
                        bin_ids[b].extend(ids)
                        placed = True
                        break
                if not placed:
                    bin_loads.append(e)
                    bin_ids.append(list(ids))
            min_b = 0
            min_l = bin_loads[0]
            for b in range(1, len(bin_loads)):
                if bin_loads[b] < min_l:
                    min_l = bin_loads[b]
                    min_b = b
            for b in range(len(bin_loads)):
                if b != min_b:
                    closed_trees.append([d + bin_loads[b], bin_ids[b]])
            return [[d + bin_loads[min_b], bin_ids[min_b]]]

        # WFD cost-optimal bin count search without list allocations during search
        b_min = (total_e + cap - 1) // cap
        if b_min < 1:
            b_min = 1
        max_pos = len(pos)
        es = [e for e, _ in pos]

        def run_wfd_cost(b_cnt):
            if b_cnt == max_pos:
                loads = es
            else:
                loads = es[:b_cnt]
                if b_cnt <= 8:
                    for e in es[b_cnt:]:
                        best_b = 0
                        best_l = loads[0]
                        for b in range(1, b_cnt):
                            if loads[b] < best_l:
                                best_l = loads[b]
                                best_b = b
                        if best_l + e > cap:
                            return 1e30
                        loads[best_b] = best_l + e
                elif b_cnt <= 48:
                    for e in es[b_cnt:]:
                        best_l = min(loads)
                        if best_l + e > cap:
                            return 1e30
                        loads[loads.index(best_l)] = best_l + e
                else:
                    heap = [(loads[b], b) for b in range(b_cnt)]
                    heapify(heap)
                    for e in es[b_cnt:]:
                        best_l, best_b = heap[0]
                        if best_l + e > cap:
                            return 1e30
                        new_l = best_l + e
                        loads[best_b] = new_l
                        heapreplace(heap, (new_l, best_b))
            cur_cost = 0.0
            for load in loads:
                u = d + load
                cur_cost += base_c + u + inv_M_06 * u * u
            return cur_cost

        e_opt = ((base_c + d + inv_M_06 * d * d) / inv_M_06) ** 0.5
        if e_opt < cap:
            n_big = 0
            sum_big = 0
            for e in es:
                if e >= e_opt:
                    n_big += 1
                    sum_big += e
                else:
                    break
            b_start = n_big + int((total_e - sum_big) / e_opt + 0.5)
            if b_start < b_min:
                b_start = b_min
            elif b_start > max_pos:
                b_start = max_pos
        else:
            b_start = b_min

        best_cost = 1e30
        best_b_cnt = -1

        c0 = run_wfd_cost(b_start)
        if c0 < 1e29:
            best_cost = c0
            best_b_cnt = b_start
            b_cnt = b_start - 1
            while b_cnt >= b_min:
                c2 = run_wfd_cost(b_cnt)
                if c2 >= best_cost:
                    break
                best_cost = c2
                best_b_cnt = b_cnt
                b_cnt -= 1
            b_cnt = b_start + 1
            while b_cnt <= max_pos:
                c2 = run_wfd_cost(b_cnt)
                if c2 < best_cost:
                    best_cost = c2
                    best_b_cnt = b_cnt
                    b_cnt += 1
                else:
                    break
        else:
            b_cnt = b_start + 1
            while b_cnt <= max_pos:
                c2 = run_wfd_cost(b_cnt)
                if c2 < 1e29:
                    if c2 < best_cost:
                        best_cost = c2
                        best_b_cnt = b_cnt
                        b_cnt += 1
                    else:
                        break
                elif best_b_cnt != -1:
                    break
                else:
                    b_cnt += 1

        if best_b_cnt != -1:
            best_loads = es[:best_b_cnt]
            best_ids = [list(ids) for _, ids in pos[:best_b_cnt]]
            if best_b_cnt <= 8:
                for e, ids in pos[best_b_cnt:]:
                    best_b = 0
                    best_l = best_loads[0]
                    for b in range(1, best_b_cnt):
                        if best_loads[b] < best_l:
                            best_l = best_loads[b]
                            best_b = b
                    best_loads[best_b] = best_l + e
                    best_ids[best_b].extend(ids)
            elif best_b_cnt <= 48:
                for e, ids in pos[best_b_cnt:]:
                    best_l = min(best_loads)
                    best_b = best_loads.index(best_l)
                    best_loads[best_b] = best_l + e
                    best_ids[best_b].extend(ids)
            else:
                heap = [(best_loads[b], b) for b in range(best_b_cnt)]
                heapify(heap)
                for e, ids in pos[best_b_cnt:]:
                    best_l, best_b = heap[0]
                    new_l = best_l + e
                    best_loads[best_b] = new_l
                    best_ids[best_b].extend(ids)
                    heapreplace(heap, (new_l, best_b))
        else:
            # FFD fallback
            best_loads = []
            best_ids = []
            for e, ids in pos:
                placed = False
                for b in range(len(best_loads)):
                    if best_loads[b] + e <= cap:
                        best_loads[b] += e
                        best_ids[b].extend(ids)
                        placed = True
                        break
                if not placed:
                    best_loads.append(e)
                    best_ids.append(list(ids))

        if d == 0:
            for b in range(len(best_loads)):
                if best_loads[b] > 0:
                    closed_trees.append([best_loads[b], best_ids[b]])
            return []

        non_empty = [b for b in range(len(best_loads)) if best_loads[b] > 0]
        if len(non_empty) == 1:
            b = non_empty[0]
            return [[d + best_loads[b], best_ids[b]]]

        min_b = non_empty[0]
        min_l = best_loads[min_b]
        for b in non_empty[1:]:
            if best_loads[b] < min_l:
                min_l = best_loads[b]
                min_b = b
        for b in non_empty:
            if b != min_b:
                closed_trees.append([d + best_loads[b], best_ids[b]])
        return [[d + best_loads[min_b], best_ids[min_b]]]

    def build_trie_pack(mode):
        closed_trees = []
        stack = [[0, []]]
        for i in range(m):
            cur_chunk = [u_lens[i], [i]]
            h_out = adj_lcp[i] if i < k_len else 0
            top_d = stack[-1][0]
            if h_out > top_d:
                stack.append([h_out, [cur_chunk]])
            elif h_out == top_d:
                stack[-1][1].append(cur_chunk)
            else:
                stack[-1][1].append(cur_chunk)
                while stack[-1][0] > h_out:
                    d_pop, chunks_pop = stack.pop()
                    open_c = pack_at_depth(d_pop, chunks_pop, closed_trees, mode)
                    if stack[-1][0] >= h_out:
                        stack[-1][1].extend(open_c)
                    else:
                        stack.append([h_out, open_c])
                        break
        pack_at_depth(0, stack[0][1], closed_trees, mode)
        for t in closed_trees:
            t[1].sort()
        return closed_trees

    adj_lcp_0 = [0] + adj_lcp

    def build_contiguous_dp():
        pref = [0] * (m + 1)
        pref[1] = u_lens[0]
        for i in range(1, m):
            pref[i + 1] = pref[i] + u_lens[i] - adj_lcp[i - 1]
        start_off = [pref[idx] - adj_lcp_0[idx] for idx in range(m)]
        inf = 1e30
        dp = [inf] * (m + 1)
        parent = [0] * (m + 1)
        dp[0] = 0.0
        l_min = 0
        for r in range(m):
            r1 = r + 1
            pr1 = pref[r1]
            best_val = inf
            best_l = r
            for left in range(r, l_min - 1, -1):
                u = pr1 - start_off[left]
                if u > M:
                    break
                cand = dp[left] + base_c + u + inv_M_06 * u * u
                if cand < best_val:
                    best_val = cand
                    best_l = left
            dp[r1] = best_val
            parent[r1] = best_l
            l_min = best_l
        trees = []
        cur = m
        while cur > 0:
            left = parent[cur]
            u = pref[cur] - start_off[left]
            trees.append([u, list(range(left, cur))])
            cur = left
        trees.reverse()
        return trees

    split_u_thresh = (0.08 / 0.3) * M * M
    zero_lcp_limit = (0.08 / 1.2) * M * M

    def refine_trees(trees):
        def pair_um(ui, ai, uj, aj):
            if ai[-1] < aj[0]:
                if comp[ai[-1]] != comp[aj[0]]:
                    return M + 1 if ui * uj >= zero_lcp_limit else ui + uj
                return ui + uj - lcp_pair(ai[-1], aj[0])
            if aj[-1] < ai[0]:
                if comp[aj[-1]] != comp[ai[0]]:
                    return M + 1 if ui * uj >= zero_lcp_limit else ui + uj
                return ui + uj - lcp_pair(aj[-1], ai[0])
            return merged_u(ai, aj, ui, uj)

        def merge_pass(tr_list):
            while len(tr_list) > 140:
                k = len(tr_list)
                costs_k = [base_c + u + inv_M_06 * u * u for u, _ in tr_list]
                order_k = sorted(range(k), key=lambda idx: tr_list[idx][1][0])
                small_k = sorted(range(k), key=lambda idx: tr_list[idx][0])[:16]
                small_set = set(small_k)
                cands = []
                for pos_i in range(k):
                    i = order_k[pos_i]
                    ui, ai = tr_list[i]
                    ci = costs_k[i]
                    end_w = pos_i + 16
                    if end_w > k:
                        end_w = k
                    for pos_j in range(pos_i + 1, end_w):
                        j = order_k[pos_j]
                        uj, aj = tr_list[j]
                        um = pair_um(ui, ai, uj, aj)
                        if um <= M:
                            gain = ci + costs_k[j] - (base_c + um + inv_M_06 * um * um)
                            if gain > 1e-9:
                                cands.append((gain, i, j, um))
                    if i not in small_set:
                        for j in small_k:
                            uj, aj = tr_list[j]
                            um = pair_um(ui, ai, uj, aj)
                            if um <= M:
                                gain = (
                                    ci + costs_k[j] - (base_c + um + inv_M_06 * um * um)
                                )
                                if gain > 1e-9:
                                    cands.append((gain, i, j, um))
                if not cands:
                    break
                cands.sort(reverse=True)
                used = [False] * k
                new_list = []
                for _, i, j, um in cands:
                    if not used[i] and not used[j]:
                        used[i] = True
                        used[j] = True
                        ai = tr_list[i][1]
                        aj = tr_list[j][1]
                        if ai[-1] < aj[0]:
                            new_list.append([um, ai + aj])
                        elif aj[-1] < ai[0]:
                            new_list.append([um, aj + ai])
                        else:
                            new_list.append([um, sorted(ai + aj)])
                if not new_list:
                    break
                for i in range(k):
                    if not used[i]:
                        new_list.append(tr_list[i])
                tr_list = new_list

            k = len(tr_list)
            if k <= 1:
                return tr_list

            costs_tr = [base_c + t[0] + inv_M_06 * t[0] * t[0] for t in tr_list]
            alive = [True] * k
            best_p = [-1] * k
            best_g = [0.0] * k
            best_u_arr = [0] * k

            for i in range(k):
                ui, ai = tr_list[i]
                ci = costs_tr[i]
                for j in range(i + 1, k):
                    cj = costs_tr[j]
                    if cj <= best_g[i] and (cj <= best_g[j] or ci <= best_g[j]):
                        continue
                    uj, aj = tr_list[j]
                    um = pair_um(ui, ai, uj, aj)
                    if um <= M:
                        g = ci + cj - (base_c + um + inv_M_06 * um * um)
                        if g > 1e-9:
                            if g > best_g[i]:
                                best_g[i] = g
                                best_p[i] = j
                                best_u_arr[i] = um
                            if g > best_g[j]:
                                best_g[j] = g
                                best_p[j] = i
                                best_u_arr[j] = um

            def find_best_for(i):
                ui, ai = tr_list[i]
                ci = costs_tr[i]
                bg = 1e-9
                bp = -1
                bu = 0
                for p in range(k):
                    if p == i or not alive[p]:
                        continue
                    cp = costs_tr[p]
                    bgp = best_g[p]
                    if cp <= bg and (cp <= bgp or ci <= bgp):
                        continue
                    up, ap = tr_list[p]
                    um = pair_um(ui, ai, up, ap)
                    if um <= M:
                        g = ci + cp - (base_c + um + inv_M_06 * um * um)
                        if g > bg:
                            bg = g
                            bp = p
                            bu = um
                        if g > bgp and g > 1e-9:
                            best_g[p] = g
                            best_p[p] = i
                            best_u_arr[p] = um
                best_p[i] = bp
                best_g[i] = bg if bp != -1 else 0.0
                best_u_arr[i] = bu

            while True:
                best_i = -1
                best_gain = 1e-9
                for i in range(k):
                    if alive[i] and best_g[i] > best_gain:
                        best_gain = best_g[i]
                        best_i = i
                if best_i == -1:
                    break
                i = best_i
                j = best_p[i]
                um = best_u_arr[i]
                ai = tr_list[i][1]
                aj = tr_list[j][1]
                if ai[-1] < aj[0]:
                    tr_list[i] = [um, ai + aj]
                elif aj[-1] < ai[0]:
                    tr_list[i] = [um, aj + ai]
                else:
                    tr_list[i] = [um, sorted(ai + aj)]
                costs_tr[i] = base_c + um + inv_M_06 * um * um
                alive[j] = False
                best_p[j] = -1
                best_g[j] = 0.0
                best_p[i] = -1
                best_g[i] = 0.0
                dirty = []
                for p in range(k):
                    if alive[p] and p != i and (best_p[p] == i or best_p[p] == j):
                        best_p[p] = -1
                        best_g[p] = 0.0
                        dirty.append(p)
                find_best_for(i)
                for p in dirty:
                    find_best_for(p)

            return [tr_list[i] for i in range(k) if alive[i]]

        def split_pass(tr_list):
            out = []
            stack = list(tr_list)
            did_split = False
            while stack:
                t = stack.pop()
                u_t, items = t
                k = len(items)
                if k < 2 or u_t * u_t <= split_u_thresh:
                    out.append(t)
                    continue
                pref_u = [0] * k
                lcps = [0] * k
                u = u_lens[items[0]]
                pref_u[0] = u
                prev = items[0]
                comps = []
                cur_start = 0
                cur_u_base = 0
                for j in range(1, k):
                    cur = items[j]
                    lcp_j = lcp_pair(prev, cur)
                    lcps[j] = lcp_j
                    if lcp_j == 0:
                        comps.append((u - cur_u_base, cur_start, j))
                        cur_start = j
                        cur_u_base = u
                    u += u_lens[cur] - lcp_j
                    pref_u[j] = u
                    prev = cur
                comps.append((u - cur_u_base, cur_start, k))
                c_orig = base_c + u_t + inv_M_06 * u_t * u_t
                best_j = -1
                best_cost = c_orig - 1e-9
                best_ul = 0
                best_ur = 0
                ur = u_lens[items[k - 1]]
                for j in range(k - 1, 0, -1):
                    ul = pref_u[j - 1]
                    c_split = 2.0 * base_c + ul + ur + inv_M_06 * (ul * ul + ur * ur)
                    if c_split < best_cost:
                        best_cost = c_split
                        best_j = j
                        best_ul = ul
                        best_ur = ur
                    ur += u_lens[items[j - 1]] - lcps[j]
                best_ext = None
                if len(comps) >= 3:
                    for uc, ca, cb in comps:
                        if ca > 0 and cb < k:
                            rem_u = u_t - uc
                            c_ext = (
                                2.0 * base_c
                                + uc
                                + rem_u
                                + inv_M_06 * (uc * uc + rem_u * rem_u)
                            )
                            if c_ext < best_cost:
                                best_cost = c_ext
                                best_ext = (ca, cb, uc, rem_u)
                if best_ext is not None:
                    ca, cb, uc, rem_u = best_ext
                    stack.append([uc, items[ca:cb]])
                    stack.append([rem_u, items[:ca] + items[cb:]])
                    did_split = True
                elif best_j != -1:
                    stack.append([best_ur, items[best_j:]])
                    stack.append([best_ul, items[:best_j]])
                    did_split = True
                else:
                    out.append(t)
            return out, did_split

        trees = merge_pass(trees)
        trees, _ = split_pass(trees)

        # Sequence moves across neighboring/component/smallest trees
        item_to_tree = [0] * m
        for ti, (_, items) in enumerate(trees):
            for x in items:
                item_to_tree[x] = ti

        for _ in range(2):
            moved = False
            k = len(trees)
            if k <= 1:
                break
            tree_costs = [
                base_c + ut + inv_M_06 * ut * ut if it else 0.0 for ut, it in trees
            ]

            left_diff = [-1] * m
            last_c = -1
            last_t = -1
            prev_t = -1
            for xi in range(m):
                c = comp[xi]
                if c != last_c:
                    last_c = c
                    last_t = -1
                    prev_t = -1
                tx = item_to_tree[xi]
                if tx != last_t:
                    left_diff[xi] = last_t
                    prev_t = last_t
                    last_t = tx
                else:
                    left_diff[xi] = prev_t

            right_diff = [-1] * m
            last_c = -1
            last_t = -1
            prev_t = -1
            for xi in range(m - 1, -1, -1):
                c = comp[xi]
                if c != last_c:
                    last_c = c
                    last_t = -1
                    prev_t = -1
                tx = item_to_tree[xi]
                if tx != last_t:
                    right_diff[xi] = last_t
                    prev_t = last_t
                    last_t = tx
                else:
                    right_diff[xi] = prev_t

            def get_two_mins():
                m1 = -1
                m2 = -1
                u1 = M + 1
                u2 = M + 1
                for ti, (ut, it) in enumerate(trees):
                    if not it:
                        continue
                    if ut < u1:
                        u2 = u1
                        m2 = m1
                        u1 = ut
                        m1 = ti
                    elif ut < u2:
                        u2 = ut
                        m2 = ti
                return m1, m2

            t_min1, t_min2 = get_two_mins()
            for x in range(m):
                ta = item_to_tree[x]
                ua, ita = trees[ta]
                if not ita:
                    continue
                pos = bisect_left(ita, x)
                n_ita = len(ita)
                if n_ita == 1:
                    ua_new = 0
                    ca_new = 0.0
                else:
                    best_lcp = 0
                    if pos > 0:
                        best_lcp = lcp_pair(ita[pos - 1], x)
                    if pos + 1 < n_ita:
                        r_lcp = lcp_pair(x, ita[pos + 1])
                        if r_lcp > best_lcp:
                            best_lcp = r_lcp
                    ua_new = ua - (u_lens[x] - best_lcp)
                    ca_new = base_c + ua_new + inv_M_06 * ua_new * ua_new
                gain_a = tree_costs[ta] - ca_new

                min_dx = u_lens[x] - max_adj[x]
                c0 = item_to_tree[x - 1] if x > 0 else -1
                c1 = item_to_tree[x + 1] if x + 1 < m else -1
                c2 = left_diff[x]
                c3 = right_diff[x]
                c4 = item_to_tree[ita[0] - 1] if ita[0] > 0 else -1
                c5 = item_to_tree[ita[-1] + 1] if ita[-1] + 1 < m else -1
                c6 = t_min1
                c7 = t_min2

                best_tb = -1
                best_net = 1e-9
                best_ub_new = 0
                best_cb_new = 0.0
                for pos_c, tb in enumerate((c0, c1, c2, c3, c4, c5, c6, c7)):
                    if tb < 0 or tb == ta:
                        continue
                    if pos_c > 0 and (
                        tb == c0
                        or (pos_c > 1 and tb == c1)
                        or (pos_c > 2 and tb == c2)
                        or (pos_c > 3 and tb == c3)
                        or (pos_c > 4 and tb == c4)
                        or (pos_c > 5 and tb == c5)
                        or (pos_c > 6 and tb == c6)
                    ):
                        continue
                    ub, itb = trees[tb]
                    if not itb or ub + min_dx > M:
                        continue
                    if (
                        gain_a - min_dx * (1.0 + inv_M_06 * (2 * ub + min_dx))
                        <= best_net
                    ):
                        continue
                    d_add = delta_add(itb, x)
                    ub_new = ub + d_add
                    if ub_new <= M:
                        cb_new = base_c + ub_new + inv_M_06 * ub_new * ub_new
                        net = gain_a - (cb_new - tree_costs[tb])
                        if net > best_net:
                            best_net = net
                            best_tb = tb
                            best_ub_new = ub_new
                            best_cb_new = cb_new

                split_solo = False
                if ua_new > 0 and ua * ua > split_u_thresh:
                    ux = u_lens[x]
                    cx = base_c + ux + inv_M_06 * ux * ux
                    if gain_a - cx > best_net:
                        best_net = gain_a - cx
                        split_solo = True

                if split_solo:
                    ita.pop(pos)
                    trees[ta][0] = ua_new
                    tree_costs[ta] = ca_new
                    ux = u_lens[x]
                    new_idx = len(trees)
                    trees.append([ux, [x]])
                    tree_costs.append(base_c + ux + inv_M_06 * ux * ux)
                    item_to_tree[x] = new_idx
                    moved = True
                    if (
                        ta == t_min1
                        or ta == t_min2
                        or t_min2 == -1
                        or ua_new < trees[t_min2][0]
                        or ux < trees[t_min2][0]
                    ):
                        t_min1, t_min2 = get_two_mins()
                elif best_tb != -1:
                    ita.pop(pos)
                    trees[ta][0] = ua_new
                    tree_costs[ta] = ca_new
                    itb = trees[best_tb][1]
                    ins = bisect_left(itb, x)
                    itb.insert(ins, x)
                    trees[best_tb][0] = best_ub_new
                    tree_costs[best_tb] = best_cb_new
                    item_to_tree[x] = best_tb
                    moved = True
                    if (
                        not ita
                        or ta == t_min1
                        or ta == t_min2
                        or best_tb == t_min1
                        or best_tb == t_min2
                        or t_min2 == -1
                        or ua_new < trees[t_min2][0]
                    ):
                        t_min1, t_min2 = get_two_mins()

            if not moved:
                break
            trees = [t for t in trees if t[1]]
            for ti, (_, items) in enumerate(trees):
                for x in items:
                    item_to_tree[x] = ti

        trees = merge_pass(trees)
        trees, did_split = split_pass(trees)
        if did_split:
            trees = merge_pass(trees)
        return trees

    def schedule_ranks(trees, init_assign=None):
        k = len(trees)
        costs = [base_c + t[0] + inv_M_06 * t[0] * t[0] for t in trees]
        if R == 1:
            return [0] * k, sum(costs)

        avg_load = sum(costs) / R

        def local_balance(assign, rank_loads, rank_trees):
            for _ in range(120):
                r_max = 0
                l_max = rank_loads[0]
                r_min = 0
                l_min = rank_loads[0]
                for r in range(1, R):
                    lr = rank_loads[r]
                    if lr > l_max:
                        l_max = lr
                        r_max = r
                    if lr < l_min:
                        l_min = lr
                        r_min = r
                if l_max - l_min < 1e-6 * l_max or l_max <= avg_load * 1.00001:
                    break

                max_list = rank_trees[r_max]

                # 1) Try moving a tree from r_max to r_min
                best_t = -1
                best_new = l_max - 1e-9
                for idx_m, t1 in enumerate(max_list):
                    c1 = costs[t1]
                    nl_max = l_max - c1
                    nl_min = l_min + c1
                    cand = nl_max if nl_max > nl_min else nl_min
                    if cand < best_new:
                        best_new = cand
                        best_t = idx_m
                if best_t != -1:
                    t1 = max_list.pop(best_t)
                    rank_trees[r_min].append(t1)
                    assign[t1] = r_min
                    rank_loads[r_max] -= costs[t1]
                    rank_loads[r_min] += costs[t1]
                    continue

                # 2) Try 1-for-1 swap between r_max and any other rank
                best_swap = None
                best_new = l_max - 1e-9
                for idx1, t1 in enumerate(max_list):
                    c1 = costs[t1]
                    for r in range(R):
                        if r == r_max:
                            continue
                        lr = rank_loads[r]
                        if lr >= best_new - 1e-9:
                            continue
                        for idx2, t2 in enumerate(rank_trees[r]):
                            c2 = costs[t2]
                            if c1 <= c2:
                                continue
                            diff = c1 - c2
                            nl_max = l_max - diff
                            nl_r = lr + diff
                            cand = nl_max if nl_max > nl_r else nl_r
                            if cand < best_new:
                                best_new = cand
                                best_swap = (idx1, r, idx2)
                if best_swap is not None:
                    idx1, r, idx2 = best_swap
                    t1 = max_list[idx1]
                    t2 = rank_trees[r][idx2]
                    max_list[idx1] = t2
                    rank_trees[r][idx2] = t1
                    assign[t1] = r
                    assign[t2] = r_max
                    diff = costs[t1] - costs[t2]
                    rank_loads[r_max] -= diff
                    rank_loads[r] += diff
                    continue

                # 3) Try 2-for-1, 1-for-2, and 2-for-2 swaps between r_max and lightest ranks
                light_ranks = sorted(
                    (
                        r
                        for r in range(R)
                        if r != r_max and rank_loads[r] < l_max - 1e-9
                    ),
                    key=rank_loads.__getitem__,
                )[:3]
                n_max = len(max_list)
                improved = False

                if n_max <= 16:
                    best_21 = None
                    best_12 = None
                    best_22 = None
                    best_new = l_max - 1e-9

                    for r_o in light_ranks:
                        oth_list = rank_trees[r_o]
                        n_oth = len(oth_list)
                        if n_oth > 16:
                            continue
                        lr = rank_loads[r_o]

                        for idx1 in range(n_max):
                            c1 = costs[max_list[idx1]]
                            for ia in range(n_oth):
                                ca = costs[oth_list[ia]]
                                for ib in range(ia + 1, n_oth):
                                    diff = c1 - (ca + costs[oth_list[ib]])
                                    if diff <= 0.0:
                                        continue
                                    nl_max = l_max - diff
                                    nl_o = lr + diff
                                    cand = nl_max if nl_max > nl_o else nl_o
                                    if cand < best_new:
                                        best_new = cand
                                        best_21 = (r_o, idx1, ia, ib)
                                        best_12 = None
                                        best_22 = None

                        for ia in range(n_max):
                            ca = costs[max_list[ia]]
                            for ib in range(ia + 1, n_max):
                                cab = ca + costs[max_list[ib]]
                                for idx2 in range(n_oth):
                                    diff = cab - costs[oth_list[idx2]]
                                    if diff <= 0.0:
                                        continue
                                    nl_max = l_max - diff
                                    nl_o = lr + diff
                                    cand = nl_max if nl_max > nl_o else nl_o
                                    if cand < best_new:
                                        best_new = cand
                                        best_12 = (r_o, ia, ib, idx2)
                                        best_21 = None
                                        best_22 = None

                        if (
                            2 <= n_max <= 14
                            and 2 <= n_oth <= 14
                            and r_o in light_ranks[:2]
                        ):
                            p_max = sorted(
                                (costs[max_list[a]] + costs[max_list[b]], a, b)
                                for a in range(n_max)
                                for b in range(a + 1, n_max)
                            )
                            p_oth = sorted(
                                (costs[oth_list[a]] + costs[oth_list[b]], a, b)
                                for a in range(n_oth)
                                for b in range(a + 1, n_oth)
                            )
                            target = 0.5 * (l_max - lr)
                            pm = len(p_max)
                            po = len(p_oth)
                            ip = 0
                            iq = 0
                            while ip < pm and iq < po:
                                s1, a1, b1 = p_max[ip]
                                s2, a2, b2 = p_oth[iq]
                                diff = s1 - s2
                                if diff <= 0.0:
                                    ip += 1
                                else:
                                    nl_max = l_max - diff
                                    nl_o = lr + diff
                                    cand = nl_max if nl_max > nl_o else nl_o
                                    if cand < best_new:
                                        best_new = cand
                                        best_22 = (r_o, a1, b1, a2, b2)
                                        best_21 = None
                                        best_12 = None
                                    if diff < target:
                                        ip += 1
                                    else:
                                        iq += 1

                    if best_21 is not None:
                        r_o, idx1, ia, ib = best_21
                        oth_list = rank_trees[r_o]
                        t1 = max_list.pop(idx1)
                        tb = oth_list.pop(ib)
                        ta = oth_list.pop(ia)
                        max_list.append(ta)
                        max_list.append(tb)
                        oth_list.append(t1)
                        assign[t1] = r_o
                        assign[ta] = r_max
                        assign[tb] = r_max
                        diff = costs[t1] - (costs[ta] + costs[tb])
                        rank_loads[r_max] -= diff
                        rank_loads[r_o] += diff
                        improved = True
                    elif best_12 is not None:
                        r_o, ia, ib, idx2 = best_12
                        oth_list = rank_trees[r_o]
                        tb = max_list.pop(ib)
                        ta = max_list.pop(ia)
                        t2 = oth_list.pop(idx2)
                        max_list.append(t2)
                        oth_list.append(ta)
                        oth_list.append(tb)
                        assign[t2] = r_max
                        assign[ta] = r_o
                        assign[tb] = r_o
                        diff = costs[ta] + costs[tb] - costs[t2]
                        rank_loads[r_max] -= diff
                        rank_loads[r_o] += diff
                        improved = True
                    elif best_22 is not None:
                        r_o, a1, b1, a2, b2 = best_22
                        oth_list = rank_trees[r_o]
                        tb1 = max_list.pop(b1)
                        ta1 = max_list.pop(a1)
                        tb2 = oth_list.pop(b2)
                        ta2 = oth_list.pop(a2)
                        max_list.append(ta2)
                        max_list.append(tb2)
                        oth_list.append(ta1)
                        oth_list.append(tb1)
                        assign[ta2] = r_max
                        assign[tb2] = r_max
                        assign[ta1] = r_o
                        assign[tb1] = r_o
                        diff = costs[ta1] + costs[tb1] - (costs[ta2] + costs[tb2])
                        rank_loads[r_max] -= diff
                        rank_loads[r_o] += diff
                        improved = True

                # 4) Try 2-hop relay: r_max -> r1 -> r_min
                if not improved and R >= 3:
                    best_relay = None
                    best_new = l_max - 1e-9
                    for idx1, t1 in enumerate(max_list):
                        c1 = costs[t1]
                        if l_max - c1 >= best_new:
                            continue
                        for r1 in range(R):
                            if r1 == r_max or r1 == r_min:
                                continue
                            lr1 = rank_loads[r1]
                            for idx2, t2 in enumerate(rank_trees[r1]):
                                c2 = costs[t2]
                                nl_min = l_min + c2
                                if nl_min >= best_new:
                                    continue
                                nl_r1 = lr1 + c1 - c2
                                if nl_r1 >= best_new:
                                    continue
                                nl_max = l_max - c1
                                cand = nl_max if nl_max > nl_r1 else nl_r1
                                if nl_min > cand:
                                    cand = nl_min
                                if cand < best_new:
                                    best_new = cand
                                    best_relay = (idx1, r1, idx2)
                    if best_relay is not None:
                        idx1, r1, idx2 = best_relay
                        t1 = max_list.pop(idx1)
                        t2 = rank_trees[r1].pop(idx2)
                        rank_trees[r1].append(t1)
                        rank_trees[r_min].append(t2)
                        assign[t1] = r1
                        assign[t2] = r_min
                        c1 = costs[t1]
                        c2 = costs[t2]
                        rank_loads[r_max] -= c1
                        rank_loads[r1] += c1 - c2
                        rank_loads[r_min] += c2
                        improved = True

                if not improved:
                    break

        if init_assign is None:
            assign = [0] * k
            rank_loads = [0.0] * R
            rank_trees = [[] for _ in range(R)]
            t_order = sorted(range(k), key=costs.__getitem__, reverse=True)
            for ti in t_order:
                r_min = 0
                l_min = rank_loads[0]
                for r in range(1, R):
                    if rank_loads[r] < l_min:
                        l_min = rank_loads[r]
                        r_min = r
                assign[ti] = r_min
                rank_loads[r_min] += costs[ti]
                rank_trees[r_min].append(ti)
        else:
            assign = list(init_assign)
            rank_loads = [0.0] * R
            rank_trees = [[] for _ in range(R)]
            for ti, r in enumerate(assign):
                rank_loads[r] += costs[ti]
                rank_trees[r].append(ti)

        local_balance(assign, rank_loads, rank_trees)
        best_assign = assign
        best_g = max(rank_loads)
        min_g = min(rank_loads)

        if (
            init_assign is None
            and best_g - min_g > 0.0015 * best_g
            and best_g > avg_load * 1.0005
        ):
            lo_mf = avg_load
            max_c = costs[t_order[0]]
            if max_c > lo_mf:
                lo_mf = max_c
            hi_mf = best_g
            best_mf_assign = None
            for _ in range(8):
                mid = 0.5 * (lo_mf + hi_mf)
                loads = [0.0] * R
                cand_a = [0] * k
                ok = True
                for ti in t_order:
                    c = costs[ti]
                    placed = False
                    for r in range(R):
                        if loads[r] + c <= mid:
                            loads[r] += c
                            cand_a[ti] = r
                            placed = True
                            break
                    if not placed:
                        ok = False
                        break
                if ok:
                    best_mf_assign = cand_a
                    hi_mf = max(loads)
                else:
                    lo_mf = mid
            if best_mf_assign is not None:
                rl = [0.0] * R
                rt = [[] for _ in range(R)]
                for ti, r in enumerate(best_mf_assign):
                    rl[r] += costs[ti]
                    rt[r].append(ti)
                local_balance(best_mf_assign, rl, rt)
                g_mf = max(rl)
                if g_mf < best_g:
                    best_g = g_mf
                    best_assign = best_mf_assign
                    min_g = min(rl)

            if (
                best_g - min_g > 0.0015 * best_g
                and best_g > avg_load * 1.0005
                and k >= 4
            ):
                for shift in (0, 1):
                    ord_p = list(t_order)
                    for idx_p in range(shift, k - 1, 2):
                        ord_p[idx_p], ord_p[idx_p + 1] = ord_p[idx_p + 1], ord_p[idx_p]
                    ca = [0] * k
                    rl = [0.0] * R
                    rt = [[] for _ in range(R)]
                    for ti in ord_p:
                        r_m = 0
                        l_m = rl[0]
                        for r in range(1, R):
                            if rl[r] < l_m:
                                l_m = rl[r]
                                r_m = r
                        ca[ti] = r_m
                        rl[r_m] += costs[ti]
                        rt[r_m].append(ti)
                    local_balance(ca, rl, rt)
                    g_p = max(rl)
                    if g_p < best_g:
                        best_g = g_p
                        best_assign = ca

        return best_assign, best_g

    def straggler_optimize(trees, assign, t_gpu):
        if R == 1:
            return trees, assign, t_gpu
        cur_trees = [[t[0], list(t[1])] for t in trees]
        cur_assign = list(assign)
        best_tgpu = t_gpu
        best_trees = [[t[0], list(t[1])] for t in trees]
        best_assign = list(assign)

        max_iters = min(2 * R, 16)
        for _ in range(max_iters):
            rank_loads = [0.0] * R
            rank_trees = [[] for _ in range(R)]
            for ti, r in enumerate(cur_assign):
                ut = cur_trees[ti][0]
                rank_loads[r] += base_c + ut + inv_M_06 * ut * ut
                rank_trees[r].append(ti)

            r_max = 0
            l_max = rank_loads[0]
            r_min = 0
            l_min = rank_loads[0]
            for r in range(1, R):
                lr = rank_loads[r]
                if lr > l_max:
                    l_max = lr
                    r_max = r
                if lr < l_min:
                    l_min = lr
                    r_min = r

            if l_max - l_min < 0.002 * l_max:
                break

            best_op = None
            best_pair_max = l_max - 1e-6

            # Try splitting a tree on r_max and placing half on r_min
            for ti in rank_trees[r_max]:
                ut, items = cur_trees[ti]
                kt = len(items)
                if kt < 2:
                    continue
                ct = base_c + ut + inv_M_06 * ut * ut
                pref_u = [0] * kt
                lcps = [0] * kt
                u = u_lens[items[0]]
                pref_u[0] = u
                prev = items[0]
                for j in range(1, kt):
                    cur = items[j]
                    lcp_j = lcp_pair(prev, cur)
                    lcps[j] = lcp_j
                    u += u_lens[cur] - lcp_j
                    pref_u[j] = u
                    prev = cur
                ur = u_lens[items[kt - 1]]
                for j in range(kt - 1, 0, -1):
                    ul = pref_u[j - 1]
                    ca = base_c + ul + inv_M_06 * ul * ul
                    cb = base_c + ur + inv_M_06 * ur * ur
                    m1 = l_max - ct + ca
                    n1 = l_min + cb
                    p1 = m1 if m1 > n1 else n1
                    if p1 < best_pair_max:
                        best_pair_max = p1
                        best_op = ("split", ti, j, ul, ur, True)
                    m2 = l_max - ct + cb
                    n2 = l_min + ca
                    p2 = m2 if m2 > n2 else n2
                    if p2 < best_pair_max:
                        best_pair_max = p2
                        best_op = ("split", ti, j, ul, ur, False)
                    ur += u_lens[items[j - 1]] - lcps[j]

            # Try moving 1 sequence from a tree on r_max to a tree on one of the lightest ranks
            max_cands = rank_trees[r_max][:10]
            light_targets = sorted(
                (r for r in range(R) if r != r_max and rank_loads[r] < best_pair_max),
                key=rank_loads.__getitem__,
            )[:3]
            target_pairs = []
            for r_t in light_targets:
                lr_t = rank_loads[r_t]
                r_cands = sorted(rank_trees[r_t], key=lambda idx: cur_trees[idx][0])[
                    :10
                ]
                for t2 in r_cands:
                    u2 = cur_trees[t2][0]
                    target_pairs.append(
                        (lr_t, t2, u2, base_c + u2 + inv_M_06 * u2 * u2)
                    )

            for t1 in max_cands:
                u1, it1 = cur_trees[t1]
                if len(it1) < 2:
                    continue
                c1 = base_c + u1 + inv_M_06 * u1 * u1
                for pos, x in enumerate(it1):
                    u1_new = u1 + delta_remove(it1, pos)
                    m1 = l_max - c1 + (base_c + u1_new + inv_M_06 * u1_new * u1_new)
                    if m1 >= best_pair_max:
                        continue
                    min_dx = u_lens[x] - max_adj[x]
                    for lr_t, t2, u2, c2 in target_pairs:
                        if lr_t >= best_pair_max:
                            break
                        if u2 + min_dx > M:
                            continue
                        it2 = cur_trees[t2][1]
                        u2_new = u2 + delta_add(it2, x)
                        if u2_new <= M:
                            n2 = (
                                lr_t
                                - c2
                                + (base_c + u2_new + inv_M_06 * u2_new * u2_new)
                            )
                            p = m1 if m1 > n2 else n2
                            if p < best_pair_max:
                                best_pair_max = p
                                best_op = ("move", t1, pos, x, u1_new, t2, u2_new)

            if best_op is None:
                break

            if best_op[0] == "split":
                _, ti, j, ul, ur, keep_left = best_op
                items = cur_trees[ti][1]
                left_items = items[:j]
                right_items = items[j:]
                if keep_left:
                    cur_trees[ti] = [ul, left_items]
                    cur_trees.append([ur, right_items])
                else:
                    cur_trees[ti] = [ur, right_items]
                    cur_trees.append([ul, left_items])
                cur_assign.append(r_min)
            else:
                _, t1, pos, x, u1_new, t2, u2_new = best_op
                cur_trees[t1][1].pop(pos)
                cur_trees[t1][0] = u1_new
                it2 = cur_trees[t2][1]
                it2.insert(bisect_left(it2, x), x)
                cur_trees[t2][0] = u2_new

            cur_assign, cur_g = schedule_ranks(cur_trees, cur_assign)

            if cur_g < best_tgpu - 1e-9:
                best_tgpu = cur_g
                best_trees = [[t[0], list(t[1])] for t in cur_trees]
                best_assign = list(cur_assign)

        if best_tgpu < t_gpu - 1e-9:
            a2, g2 = schedule_ranks(best_trees, None)
            if g2 < best_tgpu - 1e-9:
                best_assign, best_tgpu = a2, g2

        return best_trees, best_assign, best_tgpu

    # Generate diverse initial packings, refine, and pick lowest makespan T_GPU
    raw_candidates = [
        build_trie_pack(0),
        build_trie_pack(1),
        build_contiguous_dp(),
    ]

    best_final_tgpu = 1e30
    best_final_trees = None
    best_final_assign = None
    seen_sigs = set()
    seen_refined = set()

    for raw in raw_candidates:
        sig = tuple(sorted(tuple(t[1]) for t in raw))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        refined = refine_trees(raw)
        rsig = tuple(sorted(tuple(t[1]) for t in refined))
        if rsig in seen_refined:
            continue
        seen_refined.add(rsig)
        sum_c = 0.0
        for t in refined:
            ut = t[0]
            sum_c += base_c + ut + inv_M_06 * ut * ut
        if sum_c / R >= best_final_tgpu * 1.001:
            continue
        assign, t_gpu = schedule_ranks(refined)
        opt_trees, opt_assign, opt_tgpu = straggler_optimize(refined, assign, t_gpu)
        if opt_tgpu < best_final_tgpu:
            best_final_tgpu = opt_tgpu
            best_final_trees = opt_trees
            best_final_assign = opt_assign

    res = []
    for ti, (_, items) in enumerate(best_final_trees):
        r = best_final_assign[ti]
        seq_ids = []
        for it in items:
            seq_ids.extend(u_ids[it])
        res.append((r, seq_ids))
    return res


def pack_sequences_for_areal_tree_attn(
    sequences: Sequence[Sequence[int]],
    max_tokens_per_tree: int,
    num_ranks: int = 1,
) -> list[list[list[int]]]:
    """Drop-in adapter returning per-rank packed tree sequence-index groups for AReaL Tree Attention.

    Args:
        sequences: N token-ID sequences (1 <= len(s) <= max_tokens_per_tree).
        max_tokens_per_tree: Maximum unique prefix-trie node capacity M per packed tree.
        num_ranks: Number of data-parallel GPU ranks R (default 1 for single-rank callers).

    Returns:
        A list of length `num_ranks`, where `result[rank_id]` is a list of trees
        (each tree is a non-empty `list[int]` of original sequence indices in `0..N-1`),
        compatible with AReaL's per-rank tree batch execution.
    """
    if num_ranks <= 0:
        raise ValueError(f"num_ranks must be >= 1, got {num_ranks}")
    if max_tokens_per_tree <= 0:
        raise ValueError(f"max_tokens_per_tree must be >= 1, got {max_tokens_per_tree}")
    for seq in sequences:
        if len(seq) > max_tokens_per_tree:
            raise ValueError(
                f"Sequence length {len(seq)} exceeds max_tokens_per_tree {max_tokens_per_tree}."
            )
    per_rank: list[list[list[int]]] = [[] for _ in range(num_ranks)]
    if not sequences:
        return per_rank
    packed = pack_prefix_trees(list(sequences), max_tokens_per_tree, num_ranks)
    for rank_id, seq_indices in packed:
        per_rank[rank_id].append(list(seq_indices))
    return per_rank

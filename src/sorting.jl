# ------------------------------------------------------------------ #
#      sorting and merging primitives for (term, coeff) arrays        #
# ------------------------------------------------------------------ #
#
# Gate- and cache-agnostic: everything here takes parallel term/coeff
# arrays plus index ranges. Which primitive runs, and why it is allowed
# to assume the structure it assumes, is decided in
# `GateLookup/lookuptailmerge.jl` -- read its header first.

# A-runs up to this length skip the bucket machinery for a plain insertion sort
const _SMALL_ARUN = 32

# ------------------------------------------------------------------ #
#                    block folding (xor path, path 1)                  #
# ------------------------------------------------------------------ #

"""
    _foldblocks!(tail_t, tail_c, buf_t, buf_c, bounds, thread) -> Bool

Fold the sorted, contiguous blocks `tail[bounds[b]:bounds[b+1]-1]` into one
sorted run, pairing left to right and ping-ponging with `buf`. Returns whether
the result ended up in `tail`.

No deduplication here: a plain merge keeps every element, so each pass knows its
output positions exactly and needs no dry run. Duplicates land next to each
other and are folded by `_mergesortedhead!`'s `_foldtailrun` afterwards, the
same way it folds them for a one-block tail.
"""
function _foldblocks!(tail_t, tail_c, buf_t, buf_c, bounds::Vector{Int}, thread::Bool)
    in_tail = true
    src_t, src_c, dst_t, dst_c = tail_t, tail_c, buf_t, buf_c

    while length(bounds) > 2
        next = Int[bounds[1]]
        i = 1
        while i < length(bounds)
            if i + 1 < length(bounds)
                _parmergepairs!(dst_t, dst_c, src_t, src_c, bounds[i], bounds[i+1] - 1, bounds[i+2] - 1, thread)
                push!(next, bounds[i+2])
                i += 2
            else
                PropagationBase._copyblock!(dst_t, dst_c, src_t, src_c, bounds[i], bounds[i], bounds[i+1] - bounds[i])
                push!(next, bounds[i+1])
                i += 1
            end
        end
        bounds = next
        src_t, src_c, dst_t, dst_c = dst_t, dst_c, src_t, src_c
        in_tail = !in_tail
    end

    return in_tail
end

"""
Parallel stable merge of `src[lo1:hi1]` and `src[hi1+1:hi2]` into `dst[lo1:hi2]`.

Split like `PauliPropagation._mergesortedhead!`: cut the first run into task
ranges and `searchsortedlast` the second at those boundary values, which sends
elements EQUAL to a boundary into the earlier task -- where `_mergeslices!`,
taking from the second run only on a strict `<`, still emits them after the
first run's. Every task's output offset then follows from its two slice starts,
with no dry run, because nothing is dropped or folded.
"""
function _parmergepairs!(dst_t, dst_c, src_t, src_c, lo1::Int, hi1::Int, hi2::Int, thread::Bool)
    partitioner, ntasks = PropagationBase._preparetasks(hi1 - lo1 + 1, thread)
    if ntasks == 1
        return _mergepairs!(dst_t, dst_c, src_t, src_c, lo1, hi1, hi2, 0)
    end

    second = view(src_t, hi1+1:hi2)
    starts = Vector{Int}(undef, ntasks + 1)
    starts[1] = hi1 + 1
    starts[ntasks+1] = hi2 + 1
    @inbounds for t in 1:ntasks-1
        starts[t+1] = hi1 + 1 + searchsortedlast(second, src_t[lo1+partitioner[t].stop-1])
    end

    PropagationBase._eachtask(ntasks) do t
        r = partitioner[t]
        a_lo, a_hi = lo1 + first(r) - 1, lo1 + last(r) - 1
        b_lo, b_hi = starts[t], starts[t+1] - 1
        _mergeslices!(dst_t, dst_c, src_t, src_c, a_lo + (b_lo - hi1 - 1), a_lo, a_hi, b_lo, b_hi)
    end
    return
end

# ------------------------------------------------------------------ #
#                  head/tail merge with an emit hook                   #
# ------------------------------------------------------------------ #

"""
    _mergeemit!(out_t, out_c, head_t, head_c, n_old, tail_t, tail_c, n_tail, emit) -> count

`PauliPropagation._tailmerge_write!` as a single task, with every kept pair handed to
`emit(out_t, out_c, w, term, coeff) -> w'` instead of `_writekept!`: the emitter decides
whether the pair is written at `w` (and may do more with it, see `_Emit`), and returns the
next write position. The head `head[1:n_old]` is sorted and duplicate-free; the tail
`tail[1:n_tail]` is sorted but may hold runs of equal terms (the fold does not dedup); equal
terms are combined with `mergefunc`, head first then the tail run in order, exactly as PP does.
`out` may alias the tail's array only beyond the positions still to be read, as in PP.
"""
function _mergeemit!(out_t, out_c, head_t, head_c, n_old::Int, tail_t, tail_c, n_tail::Int, emit::E) where {E}
    i, j, w = 1, 1, 1
    @inbounds if i <= n_old && j <= n_tail
        x = head_t[i]
        y = tail_t[j]
        while true
            if x == y
                acc = mergefunc(head_c[i], tail_c[j])
                j += 1
                while j <= n_tail && tail_t[j] == y
                    acc = mergefunc(acc, tail_c[j])
                    j += 1
                end
                w = emit(out_t, out_c, w, x, acc)
                i += 1
                (i > n_old || j > n_tail) && break
                x = head_t[i]
                y = tail_t[j]
            elseif x < y
                w = emit(out_t, out_c, w, x, head_c[i])
                i += 1
                i > n_old && break
                x = head_t[i]
            else
                acc = tail_c[j]
                j += 1
                while j <= n_tail && tail_t[j] == y
                    acc = mergefunc(acc, tail_c[j])
                    j += 1
                end
                w = emit(out_t, out_c, w, y, acc)
                j > n_tail && break
                y = tail_t[j]
            end
        end
    end
    @inbounds while i <= n_old
        w = emit(out_t, out_c, w, head_t[i], head_c[i])
        i += 1
    end
    @inbounds while j <= n_tail
        y = tail_t[j]
        acc = tail_c[j]
        j += 1
        while j <= n_tail && tail_t[j] == y
            acc = mergefunc(acc, tail_c[j])
            j += 1
        end
        w = emit(out_t, out_c, w, y, acc)
    end
    return w - 1
end

# ------------------------------------------------------------------ #
#                     the A-run tail sort (path 2)                     #
# ------------------------------------------------------------------ #

# sort the tail src into dst (same relative positions); src becomes scratch
function _lookupsorttail!(dst_t, dst_c, src_t, src_c, ashift::Int, fshift::Int, nbuckets::Int, mshift::Int,
    ntasks::Int)
    n = length(src_t)
    offs = Vector{Int}(undef, nbuckets + 1)
    wsel = nbuckets - 1

    s = 1
    @inbounds while s <= n
        a = src_t[s] >> ashift
        e = s
        while e < n && (src_t[e+1] >> ashift) == a
            e += 1
        end

        if e - s + 1 <= _SMALL_ARUN
            PropagationBase._copyblock!(dst_t, dst_c, src_t, src_c, s, s, e - s + 1)
            _insertionsortpairs!(dst_t, dst_c, s, e)
        elseif ntasks > 1 && e - s + 1 >= 2 * PropagationBase._MIN_ELEMS_PER_TASK
            _parsortarun!(dst_t, dst_c, src_t, src_c, s, e, fshift, nbuckets, mshift, ntasks)
        else
            # stable counting bucket by the new field: dst gets (field, parent order)
            fill!(offs, 0)
            for i in s:e
                offs[Int((src_t[i] >> fshift) & wsel)+2] += 1
            end
            offs[1] = s - 1
            for b in 2:nbuckets+1
                offs[b] += offs[b-1]
            end
            for i in s:e
                pos = (offs[Int((src_t[i] >> fshift) & wsel)+1] += 1)
                dst_t[pos] = src_t[i]
                dst_c[pos] = src_c[i]
            end
            blo = s
            for b in 1:nbuckets
                bhi = offs[b]
                bhi - blo > 0 && _sortbucket!(dst_t, dst_c, src_t, src_c, blo, bhi, mshift)
                blo = bhi + 1
            end
        end
        s = e + 1
    end
    return
end

# one A-run src[s:e] too long for a single task (>= 2 chunks, AK's partitioner form spawns
# unconditionally): parallel stable counting bucket (per-chunk histograms -> bucket-major
# prefix -> per-chunk scatter, chunk order = parent order), then one task per bucket. The
# bucket key is extended by the t sites right below the field (middle sites for a
# non-adjacent pair) until there are >= 4 buckets per task: inside such a bucket the
# parents are still ordered (old field, rest), so the run structure _sortbucket! relies on
# is unchanged and the buckets stay independent
function _parsortarun!(dst_t, dst_c, src_t, src_c, s::Int, e::Int, fshift::Int, nbuckets::Int, mshift::Int,
    ntasks::Int)
    tmax = (fshift - mshift) >> 1
    t = 0
    while t < tmax && nbuckets << 2t < 4ntasks
        t += 1
    end
    fshift -= 2t
    nbuckets <<= 2t
    wsel = nbuckets - 1

    tp = AK.TaskPartitioner(e - s + 1, ntasks, PropagationBase._MIN_ELEMS_PER_TASK)
    nch = tp.num_tasks
    counts = Matrix{Int}(undef, nbuckets, nch)
    PropagationBase._eachtask(nch) do j
        r = tp[j]
        h = zeros(Int, nbuckets)
        @inbounds for i in r
            h[Int((src_t[s-1+i] >> fshift) & wsel)+1] += 1
        end
        counts[:, j] = h
    end
    # exclusive prefix, bucket-major / chunk-minor: counts[b, j] = chunk j's first write into bucket b, minus 1
    acc = s - 1
    @inbounds for b in 1:nbuckets, j in 1:nch
        counts[b, j], acc = acc, acc + counts[b, j]
    end
    PropagationBase._eachtask(nch) do j
        r = tp[j]
        o = counts[:, j]
        @inbounds for i in r
            x = src_t[s-1+i]
            pos = (o[Int((x >> fshift) & wsel)+1] += 1)
            dst_t[pos] = x
            dst_c[pos] = src_c[s-1+i]
        end
    end
    PropagationBase._eachtask(nbuckets) do b
        blo = counts[b, 1] + 1
        bhi = b < nbuckets ? counts[b+1, 1] : e
        bhi - blo > 0 && _sortbucket!(dst_t, dst_c, src_t, src_c, blo, bhi, mshift)
    end
    return
end

# adjacent sites (mshift == 0): the bucket is ≤ 4^k ascending runs. Non-adjacent pair: first a
# stable merge on the middle bits (≤ 4 runs, one per old top-site pattern), then every block
# of equal middle bits is ≤ 16 ascending runs (see the file header)
@inline function _sortbucket!(a_t, a_c, b_t, b_c, lo::Int, hi::Int, mshift::Int)
    mshift == 0 && return _naturalmergesort!(a_t, a_c, b_t, b_c, lo, hi, 0)
    _naturalmergesort!(a_t, a_c, b_t, b_c, lo, hi, mshift)
    i = lo
    @inbounds while i <= hi
        m = a_t[i] >> mshift
        j = i
        while j < hi && (a_t[j+1] >> mshift) == m
            j += 1
        end
        j > i && _naturalmergesort!(a_t, a_c, b_t, b_c, i, j, 0)
        i = j + 1
    end
    return
end

# bottom-up natural merge sort of a[lo:hi] (pairs) on the key term >> sh, b as scratch;
# result in a; stable, so sh > 0 keeps the incoming order inside equal keys
function _naturalmergesort!(a_t, a_c, b_t, b_c, lo::Int, hi::Int, sh::Int)
    sorted = true
    @inbounds for i in lo:hi-1
        if (a_t[i+1] >> sh) < (a_t[i] >> sh)
            sorted = false
            break
        end
    end
    sorted && return

    in_a = true
    while true
        st, sc, dt, dc = in_a ? (a_t, a_c, b_t, b_c) : (b_t, b_c, a_t, a_c)
        out_runs = 0
        i = lo
        @inbounds while i <= hi
            m = i
            while m < hi && !((st[m+1] >> sh) < (st[m] >> sh))
                m += 1
            end
            if m == hi
                PropagationBase._copyblock!(dt, dc, st, sc, i, i, hi - i + 1)
                out_runs += 1
                break
            end
            e = m + 1
            while e < hi && !((st[e+1] >> sh) < (st[e] >> sh))
                e += 1
            end
            _mergepairs!(dt, dc, st, sc, i, m, e, sh)
            out_runs += 1
            i = e + 1
        end
        in_a = !in_a
        if out_runs <= 1
            in_a || PropagationBase._copyblock!(a_t, a_c, b_t, b_c, lo, lo, hi - lo + 1)
            return
        end
    end
end

# stable two-pointer merge of st[lo1:hi1] and st[hi1+1:hi2] into dt[lo1:hi2] on the key term >> sh
@inline _mergepairs!(dt, dc, st, sc, lo1::Int, hi1::Int, hi2::Int, sh::Int) =
    _mergeslices!(dt, dc, st, sc, lo1, lo1, hi1, hi1 + 1, hi2, sh)

# the same for two slices that need not be adjacent, written from `w0`
@inline function _mergeslices!(dt, dc, st, sc, w0::Int, lo1::Int, hi1::Int, lo2::Int, hi2::Int, sh::Int=0)
    i, j, w = lo1, lo2, w0
    @inbounds while i <= hi1 && j <= hi2
        if (st[j] >> sh) < (st[i] >> sh)
            dt[w] = st[j]
            dc[w] = sc[j]
            j += 1
        else
            dt[w] = st[i]
            dc[w] = sc[i]
            i += 1
        end
        w += 1
    end
    @inbounds while i <= hi1
        dt[w] = st[i]
        dc[w] = sc[i]
        i += 1
        w += 1
    end
    @inbounds while j <= hi2
        dt[w] = st[j]
        dc[w] = sc[j]
        j += 1
        w += 1
    end
    return
end

@inline function _insertionsortpairs!(t, c, lo::Int, hi::Int)
    @inbounds for i in lo+1:hi
        x = t[i]
        y = c[i]
        j = i - 1
        while j >= lo && t[j] > x
            t[j+1] = t[j]
            c[j+1] = c[j]
            j -= 1
        end
        t[j+1] = x
        c[j+1] = y
    end
    return
end

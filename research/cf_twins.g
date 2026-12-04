# GAP 4. Recount of the twin pairs of research/RESULTS-cf-boundary.md, and the same question for
# clustering features that keep higher power sums.
# A twin pair of degree q: two multisets of n integers from [lo..hi] with equal power sums
# p_1..p_q and different multisets of pairwise gaps.
# Run: timeout 600 gap -q -A --quitonbreak cf_twins.g

Gaps := function(s)
  local out, i, j;
  out := [];
  for i in [1 .. Length(s)] do
    for j in [i + 1 .. Length(s)] do
      Add(out, AbsInt(s[i] - s[j]));
    od;
  od;
  Sort(out);
  return out;
end;

Twins := function(n, lo, hi, q)
  local sets, keys, perm, count, i, j, e, start;
  sets := UnorderedTuples([lo .. hi], n);
  keys := List(sets, s -> List([1 .. q], e -> Sum(s, v -> v ^ e)));
  perm := Sortex(keys);
  sets := Permuted(sets, perm);
  count := 0;
  start := 1;
  for i in [2 .. Length(keys) + 1] do
    if i > Length(keys) or keys[i] <> keys[start] then
      for j in [start .. i - 1] do
        for e in [j + 1 .. i - 1] do
          if Gaps(sets[j]) <> Gaps(sets[e]) then
            count := count + 1;
          fi;
        od;
      od;
      start := i;
    fi;
  od;
  return count;
end;

Print("degree 2 (the shipped feature): n=4 [-3,3] -> ", Twins(4, -3, 3, 2), "\n");
Print("degree 2: n=5 [-2,2] -> ", Twins(5, -2, 2, 2), "\n");
Print("degree 2: n=6 [-2,2] -> ", Twins(6, -2, 2, 2), "\n");
for q in [2, 3, 4] do
  for n in [4, 5, 6] do
    Print("degree ", q, ": n=", n, " [-6,6] -> ", Twins(n, -6, 6, q), "\n");
  od;
od;
Print("degree 4: n=6 [-9,9] -> ", Twins(6, -9, 9, 4), "\n");
Print("degree 5: n=6 [-9,9] -> ", Twins(6, -9, 9, 5), "\n");
Print("done\n");
QUIT;

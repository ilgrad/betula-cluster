\\ PARI/GP. Cross-check of cf_twins.g by a second engine, and the Prouhet construction: the split of
\\ 0 .. 2^(q+1)-1 by the parity of the binary digit sum has equal power sums up to degree q.
\\ Run: timeout 600 gp -q -f cf_twins.gp </dev/null
default(parisizemax, 6000000000);
gaps(s) = { my(o = List()); for(i = 1, #s, for(j = i+1, #s, listput(o, abs(s[i]-s[j])))); vecsort(Vec(o)); }
twins(n, lo, hi, q) = {
  my(M = Map(), key, cnt = 0, grp, L);
  forvec(v = vector(n, i, [lo, hi]),
    key = vector(q, e, sum(i = 1, n, v[i]^e));
    if(mapisdefined(M, key, &L), listput(L, v); mapput(M, key, L), mapput(M, key, List([v]))),
    1);
  grp = Mat(M);
  for(r = 1, matsize(grp)[1],
    L = Vec(grp[r, 2]);
    for(i = 1, #L, for(j = i+1, #L, if(gaps(L[i]) != gaps(L[j]), cnt++))));
  cnt;
}
print("degree 2: n=4 [-3,3] -> ", twins(4, -3, 3, 2));
print("degree 2: n=5 [-2,2] -> ", twins(5, -2, 2, 2));
print("degree 2: n=6 [-2,2] -> ", twins(6, -2, 2, 2));
for(q = 2, 4, for(n = 4, 6, print("degree ", q, ": n=", n, " [-6,6] -> ", twins(n, -6, 6, q))));
print("degree 4: n=6 [-9,9] -> ", twins(6, -9, 9, 4));
print("degree 5: n=6 [-9,9] -> ", twins(6, -9, 9, 5));

\\ Prouhet: equal power sums of every degree <= q, for q up to 12
prouhet(q) = {
  my(A = List(), B = List());
  for(v = 0, 2^(q+1) - 1, if(hammingweight(v) % 2 == 0, listput(A, v), listput(B, v)));
  for(e = 0, q, if(sum(i = 1, #A, A[i]^e) != sum(i = 1, #B, B[i]^e), return(0)));
  \\ and the first degree that separates them
  sum(i = 1, #A, A[i]^(q+1)) != sum(i = 1, #B, B[i]^(q+1));
}
print("Prouhet split agrees to degree q and differs at q+1, q = 1..12: ", vector(12, q, prouhet(q)));
\\ Gaps of the two halves. Complementing every bit maps one half onto the other when q+1 is
\\ odd, so for even q the halves are mirror images and congruent; for odd q they differ.
{prouhet_gaps(q) = my(A = List(), B = List());
  for(v = 0, 2^(q+1) - 1, if(hammingweight(v) % 2 == 0, listput(A, v), listput(B, v)));
  gaps(Vec(A)) != gaps(Vec(B))}
print("Prouhet halves have different gaps, q = 1..9: ", vector(9, q, prouhet_gaps(q)));
\\ ideal solutions of small size (degree q, size q+1): the classical ones
ideal = [[ [0,3], [1,2] ], [ [1,2,6], [0,4,5] ], [ [0,4,7,11], [1,2,9,10] ], [ [1,2,10,14,18], [0,4,8,16,17] ], [ [0,4,9,17,22,26], [1,2,12,14,24,25] ]];
{for(t = 1, #ideal, my(a = ideal[t][1], b = ideal[t][2], q = #a - 1);
  print("ideal size ", #a, ": equal to degree ", q, " -> ", vector(q, e, sum(i=1,#a,a[i]^e) == sum(i=1,#b,b[i]^e)),
        "; gaps differ -> ", gaps(a) != gaps(b)))}
\\ the repeated-element twin of degree 5 found by the search
{my(a = [-7,-7,0,0,7,7], b = [-8,-5,-3,3,5,8]);
 print("[-7,-7,0,0,7,7] vs [-8,-5,-3,3,5,8]: power sums 1..5 equal -> ", vector(5, e, sum(i=1,6,a[i]^e) == sum(i=1,6,b[i]^e)),
       ", degree 6 equal -> ", sum(i=1,6,a[i]^6) == sum(i=1,6,b[i]^6))}
\\ storage of a full moment tensor of degree q in d dimensions: binomial(d+q-1, q) numbers per leaf
print("numbers per leaf for a full degree-q tensor, d = 384: ", vector(4, q, binomial(384+q-1, q)));
print("done");

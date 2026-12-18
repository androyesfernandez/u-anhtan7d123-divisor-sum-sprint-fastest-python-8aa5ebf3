"""Divisor-sum sprint: sigma(X) for up to 128 integers below 2^62.

Strategy, fastest first:
  1. One gcd against the primorial of all primes < 1000 strips every
     small prime factor in a single C-level operation.
  2. Deterministic Miller-Rabin (Sinclair bases, valid below 2^64;
     the [2, 7, 61] tier below 2^32) settles primes immediately.
  3. Perfect powers (square / cube) are peeled by exact root checks,
     so prime powers never reach Pollard.
  4. Pairwise gcd between the remaining hard composites catches any
     shared factor for free.
  5. Pollard-Brent with batch gcd and deterministic splitmix64 seeds.
     For large survivors a short Brent run (r <= 512) acts as a
     discriminator: only then is Pollard p-1 tried (checkpoints
     B=2000, 10000), and if it misses, Brent resumes from its saved
     state instead of restarting.
"""

import os
from math import gcd, isqrt

# All 168 primes below 1000. Their product (the primorial) is built
# once at import; gcd(X, PRIMORIAL) reveals every small factor of X.
SMALL_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
    67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137,
    139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
    211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277,
    281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359,
    367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439,
    443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521,
    523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607,
    613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683,
    691, 701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773,
    787, 797, 809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863,
    877, 881, 883, 887, 907, 911, 919, 929, 937, 941, 947, 953, 967,
    971, 977, 983, 991, 997,
)

PRIMORIAL = 1
for _p in SMALL_PRIMES:
    PRIMORIAL *= _p

# Jim Sinclair's deterministic Miller-Rabin bases for n < 2^64.
MR_BASES_64 = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
# Deterministic tier for n < 2^32.
MR_BASES_32 = (2, 7, 61)

BATCH = 256          # Brent batch-gcd width
DISCRIMINATOR_R = 512  # short Brent run before gated p-1
BRENT_R_CAP = 1 << 22  # per-attempt Brent segment cap
P1_GATE = 1 << 56    # p-1 only for survivors at least this large


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    bases = MR_BASES_32 if n < 4294967296 else MR_BASES_64
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def splitmix64(z):
    """Deterministic 64-bit mixer; seeds Pollard so runs are identical."""
    z = (z + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def brent(n, y, c, r, r_cap):
    """Pollard-Brent on composite n, starting at segment length r.

    Returns (factor, y, r): factor is a nontrivial divisor, or None if
    the segment cap was reached -- in which case (y, r) is a clean
    segment-boundary state the caller can resume from with a larger
    cap. A factor equal to n signals this (y, c) attempt failed.
    """
    g = 1
    x = ys = y
    while r <= r_cap:
        x = y
        for _ in range(r):
            y = (y * y + c) % n
        k = 0
        while k < r and g == 1:
            ys = y
            q = 1
            stop = BATCH if BATCH < r - k else r - k
            for _ in range(stop):
                y = (y * y + c) % n
                q = q * (x - y) % n
            g = gcd(q, n)
            k += BATCH
        if g != 1:
            break
        r <<= 1
    if g == 1:
        return None, y, r
    if g == n:
        # Batch overshot: replay it one step at a time from ys.
        g = 1
        while g == 1:
            ys = (ys * ys + c) % n
            g = gcd(x - ys, n)
    return g, y, r


def _primes_upto(limit):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * ((limit - i * i) // i + 1)
    return [i for i in range(2, limit + 1) if sieve[i]]


def _lcm_exponent(primes, bound, prev_bound=1):
    """Product of p^e where p^e <= bound (ratio form if prev_bound > 1).

    This is lcm(1..bound) built from prime powers -- never math.lcm
    over a range, which would be astronomically slow to construct.
    """
    exp = 1
    for p in primes:
        if p > bound:
            break
        pe = p
        while pe * p <= bound:
            pe *= p
        if prev_bound > 1:
            pp = p
            while pp * p <= prev_bound:
                pp *= p
            pe //= pp
        exp *= pe
    return exp


_P1_PRIMES = None


def pollard_pminus1(n):
    """Pollard p-1, base 2, checkpoints B=2000 then B=10000."""
    global _P1_PRIMES
    if _P1_PRIMES is None:
        _P1_PRIMES = _primes_upto(10000)
    a = pow(2, _lcm_exponent(_P1_PRIMES, 2000), n)
    g = gcd(a - 1, n)
    if 1 < g < n:
        return g
    if g == n:
        return None
    a = pow(a, _lcm_exponent(_P1_PRIMES, 10000, 2000), n)
    g = gcd(a - 1, n)
    if 1 < g < n:
        return g
    return None


def pollard_factor(n):
    """One nontrivial factor of hard composite n."""
    attempt = 0
    while True:
        seed = splitmix64(n ^ (attempt * 0x9E3779B97F4A7C15))
        y = seed % n
        # c in [1, n-3]: avoids the degenerate x^2 and x^2-2 maps.
        c = 1 + splitmix64(seed) % (n - 3)
        if n >= P1_GATE:
            # Discriminator: cheap Brent first; p-1 only pays for
            # survivors whose smallest factor is likely large.
            g, y, r = brent(n, y, c, 1, DISCRIMINATOR_R)
            if g is None:
                g = pollard_pminus1(n)
                if g is None:
                    # Resume Brent from the saved segment state.
                    g, y, r = brent(n, y, c, r, BRENT_R_CAP)
        else:
            g, y, r = brent(n, y, c, 1, BRENT_R_CAP)
        if g is not None and 1 < g < n:
            return g
        attempt += 1


def _classify(stack, factors, hard):
    """Drain stack: primes into factors, powers re-pushed, rest hard."""
    while stack:
        n = stack.pop()
        if n == 1:
            continue
        if is_prime(n):
            factors[n] = factors.get(n, 0) + 1
            continue
        root = isqrt(n)
        if root * root == n:
            # Root may itself be composite, e.g. (pq)^2: push twice
            # and let each copy be classified on its own.
            stack.append(root)
            stack.append(root)
            continue
        approx = round(n ** (1.0 / 3.0))
        for cand in range(approx - 3, approx + 4):
            if cand > 1 and cand * cand * cand == n:
                stack.extend((cand, cand, cand))
                break
        else:
            hard.append(n)


def factorize(x):
    """Full prime factorization of x as a {prime: exponent} dict."""
    factors = {}
    g = gcd(x, PRIMORIAL)
    if g > 1:
        for p in SMALL_PRIMES:
            if g == 1:
                break
            if p * p > g:
                # Whatever remains of g is a single prime < 1000.
                p = g
            if g % p == 0:
                e = 0
                while x % p == 0:
                    x //= p
                    e += 1
                factors[p] = e
                while g % p == 0:
                    g //= p
    stack = [x] if x > 1 else []
    hard = []
    while True:
        _classify(stack, factors, hard)
        if not hard:
            return factors
        # Pairwise gcd between hard composites: shared factors are
        # nearly free to find and split both sides at once.
        split = False
        for i in range(len(hard)):
            for j in range(i + 1, len(hard)):
                d = gcd(hard[i], hard[j])
                if 1 < d < hard[i]:
                    n = hard.pop(i)
                    stack.append(d)
                    stack.append(n // d)
                    split = True
                    break
                if 1 < d < hard[j]:
                    n = hard.pop(j)
                    stack.append(d)
                    stack.append(n // d)
                    split = True
                    break
            if split:
                break
        if split:
            continue
        n = hard.pop()
        d = pollard_factor(n)
        stack.append(d)
        stack.append(n // d)


def sigma(x):
    result = 1
    for p, e in factorize(x).items():
        result *= (pow(p, e + 1) - 1) // (p - 1)
    return result


def main():
    in_dir = os.environ.get("MF_IN", "/input")
    out_dir = os.environ.get("MF_OUT", "/output")
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    values = list(map(int, data.split()))
    xs = values[1:1 + values[0]]
    cache = {}
    cache_get = cache.get
    lines = []
    for x in xs:
        s = cache_get(x)
        if s is None:
            s = sigma(x)
            cache[x] = s
        lines.append(str(s))
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

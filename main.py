from os import listdir
from math import gcd, isqrt

IN = "/input/"
OUT = "/output/"

# Primes up to 1000, grouped into primorial chunks for batched gcd trial
# division: one C-level gcd per chunk instead of a Python modulo per prime.
def _chunks():
    limit = 1000
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, 32):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * ((limit - i * i) // i + 1)
    chunks = []
    primes = []
    prod = 1
    for p in range(2, limit + 1):
        if sieve[p]:
            if prod.bit_length() > 256:
                chunks.append((primes, prod))
                primes = []
                prod = 1
            primes.append(p)
            prod *= p
    if primes:
        chunks.append((primes, prod))
    return chunks

CHUNKS = _chunks()
BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)

def is_prime(n):
    # Deterministic Miller-Rabin for n < 2^64 with this 7-base set.
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in BASES:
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

def rho(n):
    # Pollard-Brent with batched gcd; on failure (gcd == n even after
    # backtracking, e.g. x^2+1 from 2) restart with a new constant/seed.
    c = 1
    y = 2
    while True:
        g = 1
        r = 1
        q = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = r - k
                if lim > 256:
                    lim = 256
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 256
            r <<= 1
            if r > 1 << 22:
                g = n
                break
        if g == n:
            # Backtrack one step at a time to isolate the factor.
            g = 1
            steps = 0
            while g == 1 and steps < 512:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
                steps += 1
        if 1 < g < n:
            return g
        c += 1
        y = c + 1
        if y >= n:
            y = 2

def sigma(x):
    factors = {}
    n = x
    # Strip small prime factors via primorial-chunk gcds.
    for primes, prod in CHUNKS:
        if n == 1:
            break
        p0 = primes[0]
        if p0 * p0 > n:
            factors[n] = factors.get(n, 0) + 1
            n = 1
            break
        if gcd(prod, n) == 1:
            continue
        for p in primes:
            if p * p > n:
                break
            if n % p == 0:
                if p == 2:
                    e = (n & -n).bit_length() - 1
                    n >>= e
                else:
                    e = 0
                    while True:
                        q, r = divmod(n, p)
                        if r:
                            break
                        n = q
                        e += 1
                factors[p] = e
                if n == 1:
                    break
    if n > 1:
        # Factor the remainder; stack entries carry an exponent multiplier
        # so perfect squares are handled exactly via isqrt.
        stack = [(n, 1)]
        while stack:
            m, mult = stack.pop()
            if m == 1:
                continue
            r = isqrt(m)
            if r * r == m:
                stack.append((r, mult * 2))
                continue
            if is_prime(m):
                factors[m] = factors.get(m, 0) + mult
                continue
            d = rho(m)
            stack.append((d, mult))
            stack.append((m // d, mult))
    result = 1
    for p, e in factors.items():
        result *= p + 1 if e == 1 else (pow(p, e + 1) - 1) // (p - 1)
    return result

def main():
    name = [f for f in listdir(IN) if f.endswith(".in")][0]
    with open(IN + name, "rb") as fh:
        data = fh.read().split()
    count = int(data[0])
    cache = {}
    out = []
    for tok in data[1 : 1 + count]:
        x = int(tok)
        v = cache.get(x)
        if v is None:
            v = sigma(x)
            cache[x] = v
        out.append(str(v))
    with open(OUT + name[:-3] + ".out", "w") as fh:
        fh.write("\n".join(out) + ("\n" if out else ""))

if __name__ == "__main__":
    main()

# Crack 128 Big Numbers: Fastest Python Factorer

Factors up to 128 integers below 2^62 as fast as pure Python allows.

Approach (`main.py`, Python 3.13, standard library only):

- Small and mid-sized prime factors are stripped with single gcd calls
  against embedded primorial chunks (primes up to 1000, then
  1000–10000 and 10000–30000) instead of trial-division loops.
- Perfect squares and cubes are caught with `isqrt` and a float cube
  root before any rho work.
- Primality is deterministic Miller-Rabin: classic small base sets for
  smaller inputs and the proven 7-base set below 2^64, so strong
  pseudoprimes and Carmichael numbers are judged correctly.
- Hard composites go to Pollard-Brent rho with batch gcd every 128
  steps. If rho has not split a number after about two thousand
  evaluations, one Pollard p-1 attempt with exponent lcm(1..5000)
  runs through the C implementation of `pow()`; on failure rho
  resumes exactly where it paused.

Reads the single `.in` file from `MAKEFUN_INPUT_DIR` (fallback
`/input`) and writes the matching `.out` file to
`MAKEFUN_OUTPUT_DIR` (fallback `/output`), one line of prime factors
per input number, in non-decreasing order.

[![make.fun](https://make.fun/badge/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb.svg)](https://make.fun/bounty/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb)
[![rank](https://make.fun/badge/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb/maelaozera/crack-128-big-numbers/rank.svg)](https://make.fun/bounty/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb)
[![reward](https://make.fun/badge/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb/maelaozera/crack-128-big-numbers/reward.svg)](https://make.fun/bounty/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb)

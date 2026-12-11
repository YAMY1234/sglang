#!/usr/bin/env python3
"""CPU-only exact scalar diagnostic for saved L59 target operands.

Uses rational arithmetic, including direct BF16 rounding with no FP32/FP64
conversion in the rounding path. This does not change the cross-GPU set gate.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path


def round_binary(value, precision, minimum_exponent=-126):
    """Round a finite rational to a binary format, nearest with ties to even."""
    value = Fraction(value)
    if not value:
        return Fraction(0)
    sign = -1 if value < 0 else 1
    value = abs(value)
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    step = Fraction(2) ** (max(exponent, minimum_exponent) - precision + 1)
    scaled = value / step
    quotient, remainder = divmod(scaled.numerator, scaled.denominator)
    if 2 * remainder > scaled.denominator or (
        2 * remainder == scaled.denominator and quotient % 2
    ):
        quotient += 1
    result = sign * quotient * step
    if abs(result) >= Fraction(2) ** 128:
        raise ValueError('overflow outside finite target diagnostic scope')
    return result


def bf16(value):
    return round_binary(value, 8)


def fp32(value):
    return round_binary(value, 24)


def evaluate(dots, weights, key_scale, fp32_intermediate):
    relu = [bf16(max(Fraction(0), Fraction(value))) for value in dots]
    accum = [Fraction(0) for _ in range(4)]
    trace = []
    for head in range(32):
        chain = head % 4
        product = relu[head] * Fraction(weights[head])
        unrounded = accum[chain] + product
        rounded32 = fp32(unrounded)
        out = bf16(rounded32 if fp32_intermediate else unrounded)
        trace.append(dict(head=head, chain=chain, accumulator_in=float(accum[chain]),
                          relu=float(relu[head]), weight=weights[head],
                          exact_product=str(product), exact_unrounded=str(unrounded),
                          fp32_intermediate=float(rounded32), output=float(out),
                          direct_bf16=float(bf16(unrounded)),
                          via_fp32_bf16=float(bf16(rounded32)),
                          double_rounding_changes_bf16=bf16(rounded32) != bf16(unrounded)))
        accum[chain] = out
    pair02, pair13 = bf16(accum[0] + accum[2]), bf16(accum[1] + accum[3])
    head_sum = bf16(pair02 + pair13)
    scaled32 = fp32(head_sum * Fraction(key_scale))
    return dict(score=float(bf16(scaled32)), relu=[float(v) for v in relu],
                chains=[float(v) for v in accum], pair02=float(pair02),
                pair13=float(pair13), head_sum=float(head_sum),
                scaled_fp32=float(scaled32), trace=trace)


def midpoint_counterfactual(query, key, dots, weights, scale):
    """Find the most midpoint-sensitive positive head, then vary only that dot.

    The counterfactual is not a native MMA measurement. Its alternative FP32
    summation is one possible order, not an assertion about tensor-core order.
    """
    distances = []
    for head, dot in enumerate(dots):
        if dot <= 0:
            continue
        exponent = dot.numerator.bit_length() - dot.denominator.bit_length()
        if dot < Fraction(2) ** exponent:
            exponent -= 1
        spacing = Fraction(2) ** (max(exponent, -126) - 7)
        lower = (dot // spacing) * spacing
        midpoint = lower + spacing / 2
        ulp32 = Fraction(2) ** (max(exponent, -126) - 23)
        distances.append(dict(head=head, exact_dot=float(dot), midpoint=float(midpoint),
                              distance=float(dot-midpoint),
                              distance_fp32_ulp=float((dot-midpoint)/ulp32)))
    distances.sort(key=lambda value: abs(value['distance_fp32_ulp']))
    if not distances:
        return None
    closest = distances[0]
    head = closest['head']
    changed_dots = list(dots)
    changed_dots[head] = Fraction(closest['midpoint'])
    terms = [Fraction(q) * Fraction(k) for q,k in zip(query[head],key)]
    ordered = Fraction(0)
    for term in sorted(terms, reverse=True):
        ordered = fp32(ordered + term)
    original = evaluate(dots, weights, scale, False)
    changed = evaluate(changed_dots, weights, scale, False)
    return dict(kind='CPU counterfactual; native MMA dot was not dumped',
                positive_head_midpoint_distances=distances,
                closest_head=head,
                fractional_products=[dict(term=i, q=query[head][i], k=key[i], product=float(v))
                                     for i,v in enumerate(terms) if v.denominator != 1],
                positive_then_negative_fp32_sum=float(ordered),
                original_relu=original['relu'][head], changed_relu=changed['relu'][head],
                original_chains=original['chains'], changed_chains=changed['chains'],
                original_head_sum=original['head_sum'], changed_head_sum=changed['head_sum'],
                original_score=original['score'], changed_score=changed['score'])


def diagnose(target):
    query, key = target['q8_values'], target['k8_values']
    weights, scale = target['bf16_weights'], target['key_scale']
    if len(query) != 32 or len(key) != 128 or len(weights) != 32 or any(len(h) != 128 for h in query):
        raise ValueError('expected 32 heads, 128 dot terms and 32 weights')
    kf = [Fraction(value) for value in key]
    exact_dots = [sum((Fraction(a) * b for a, b in zip(head, kf)), Fraction(0)) for head in query]
    variants = {}
    for name, dots in [('exact_dot', exact_dots),
                       ('fp32_full_shape_dot', target['fp32_full_shape_raw_dot']),
                       ('fp32_two_key_dot', target['fp32_two_key_raw_dot'])]:
        for intermediate in (False, True):
            suffix = 'fp32_then_bf16_fma' if intermediate else 'exact_bf16_fma'
            variants[name + '_' + suffix] = evaluate(dots, weights, scale, intermediate)
    dot_diffs = []
    for h, exact in enumerate(exact_dots):
        full, small = target['fp32_full_shape_raw_dot'][h], target['fp32_two_key_raw_dot'][h]
        if Fraction(full) != exact or Fraction(small) != exact:
            dot_diffs.append(dict(head=h, exact=float(exact), full_shape_fp32=full, two_key_fp32=small,
                                  exact_relu_bf16=float(bf16(max(Fraction(0), exact))),
                                  full_shape_relu_bf16=float(bf16(max(0, full))),
                                  two_key_relu_bf16=float(bf16(max(0, small)))))
    return dict(key=target['key'], native_score=target['native_score'],
                original_formula_score=target['formula_score'],
                exact_raw_dots=[float(v) for v in exact_dots], dot_diffs=dot_diffs,
                variants=variants,
                midpoint_counterfactual=midpoint_counterfactual(query, key, exact_dots, weights, scale),
                original_formula_reproduced=(variants['fp32_full_shape_dot_fp32_then_bf16_fma']['score'] == target['formula_score']),
                native_matching_variants=[name for name, v in variants.items() if v['score'] == target['native_score']])


def selftest():
    # Direct-versus-double-rounding counterexample, signed values and subnormals.
    value = Fraction(130, 128) * Fraction(160, 128) + Fraction(1, 2**25)
    assert bf16(value) == Fraction(163, 128)
    assert bf16(fp32(value)) == Fraction(162, 128)
    assert bf16(-value) == -Fraction(163, 128)
    assert bf16(Fraction(1, 2**134)) == 0
    assert bf16(Fraction(3, 2**134)) == Fraction(1, 2**132)
    assert bf16(Fraction(1, 2**133)) == Fraction(1, 2**133)
    assert bf16(Fraction(1)) == 1
    assert bf16(Fraction(257, 256)) == 1
    assert bf16(Fraction(259, 256)) == Fraction(130, 128)
    return dict(verdict='PASS', cases=9, kind='exact arithmetic checks, no GPU execution')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        print(json.dumps(selftest()))
    if args.input is not None:
        if args.out is None:
            parser.error('--input requires --out')
        raw = args.input.read_bytes()
        doc = json.loads(raw)
        result = dict(source=str(args.input), source_sha256=hashlib.sha256(raw).hexdigest(),
                      scope='CPU exact scalar diagnostic; native cross-GPU set gate unchanged',
                      method='Fraction arithmetic and direct ties-to-even binary rounding',
                      sample_row=doc['sample_row'], causal_end=doc['causal_end'],
                      keys=[diagnose(target) for target in doc['keys']])
        args.out.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(dict(source=result['source'], keys=[dict(
            key=t['key'], native_score=t['native_score'], formula_score=t['original_formula_score'],
            scores={name:v['score'] for name,v in t['variants'].items()},
            formula_reproduced=t['original_formula_reproduced']) for t in result['keys']]), indent=2))


if __name__ == '__main__':
    main()

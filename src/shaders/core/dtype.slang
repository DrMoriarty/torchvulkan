module dtype;

/*
The dtypes kernels are written against.

A kernel takes `T : ITorchVulkan` and gets:

    T.ext_add(a, b), T.ext_exp(a), T.ext_lt(a, b), ...     every elementwise op
    castValue<T, U>(v)                                     conversion to any dtype
    T.Accum, v.toAccum(), T.fromAccum(acc)                 the type to accumulate in

The ops (IDtypeOps) are written once per family: builtin floats, builtin
integers and bfloat16. Each dtype also has a short ITorchVulkan conformance
that sets its Accum and conversions.

Integers implement the float-only ops through float32, so a kernel needs only
one entry point. The host promotes integers to float before those ops.

SPIR-V has no 64-bit exp/log/pow/trig, so float64 computes exp/exp2/expm1/
log/log2/log10/log1p/pow and the hyperbolics in true double precision from the
Chebyshev fits in VulkanDoubleMath; the circular trigonometry (sin/cos/tan and
their inverses) still routes through float32.

To add a dtype, give it an IDtypeOps and an ITorchVulkan conformance.
*/

public interface ITorchVulkan : IDtypeOps, ICastable
{
    associatedtype Accum : __BuiltinArithmeticType & ITorchVulkan;
    Accum toAccum();
    static This fromAccum(Accum v);

    // the raw element the wide vector loads walk: the dtype itself for the
    // builtin types (a wide load stays exactly the vector<T, VW> read it was),
    // uint16_t for the storage_float dtypes (no vector<T> exists for them, so
    // the same bytes arrive as a vector<uint16_t, VW> of raw patterns)
    associatedtype Vec;
    // one raw element -> the accumulate type the kernels compute in
    static Accum accumFromRaw(Vec raw);
    // the element as its raw Vec pattern and back: identity for the builtin
    // dtypes, the 16-bit bits for the storage dtypes. Pure-copy paths (the
    // weight transpose) walk buffers through Vec so the source never needs a
    // vector<T> to exist.
    Vec toVec();
    static This fromVec(Vec raw);

    // true for the storage dtypes (raw 16-bit patterns, float32
    // compute): kernels branch on it to pick their raw loads. Every other
    // dtype keeps the builtin vector loads.
    public static bool isStorage() { return false; }

    // 8 consecutive elements starting at element 8*group_index, dequantized
    // with an even/odd split (element 2j of the group in `lo`, 2j+1 in `hi`).
    // The whole-vector form is load-bearing: slangc does not unroll, so a
    // per-element loop over a loaded vector turns into a runtime loop reading
    // scratch memory and ran the packed GEMV at half the streaming rate. The
    // storage dtypes read one vector<uint32_t, 4> (a 16-byte load) and
    // dequantize each dword with two vector ops; the builtin dtypes reshuffle
    // two wide loads the same way. A dot product sums the two halves
    // independently, so both operands just have to split the same way.
    static Group8<Accum> accumGroup8(This* p, uint64_t group_index);
}

// one VW-wide group of elements starting at vector index `vec_index` from a
// contiguous base, converted to the accumulate type A. The builtin dtypes load
// vector<T, VW> and convert element-wise (what the kernels always did inline);
// the storage dtypes load the same bytes as vector<uint16_t, VW> and
// dequantize the raw patterns to float32 in registers. A defaults to T.Accum;
// the mixed GEMV passes the activation's Accum so the weight's raw patterns
// dequantize straight into the activation's arithmetic.
public vector<A, VW> wideLoad<T : ITorchVulkan, A : ITorchVulkan, let VW : int>(T* p, uint64_t vec_index)
{
    vector<T.Vec, VW> raw = *((vector<T.Vec, VW>*)(p + vec_index * VW));
    vector<A, VW> v;
    [unroll] for (int j = 0; j < VW; ++j) v[j] = castValue<T.Accum, A>(T.accumFromRaw(raw[j]));
    return v;
}

// the common form: dequantize straight into T's own accumulate type
public vector<T.Accum, VW> wideLoad<T : ITorchVulkan, let VW : int>(T* p, uint64_t vec_index)
{
    return wideLoad<T, T.Accum, VW>(p, vec_index);
}

// one 16-byte group of 8 consecutive elements, dequantized with an even/odd
// split (element 2j in `lo`, 2j+1 in `hi`). Returned BY VALUE so every step
// stays register-resident: slangc does not inline functions with out
// parameters, so an out-param form round-trips the loaded vectors through
// scratch memory and keeps the dequant loop unrolled at runtime (measured at
// half the streaming rate of the plain wide loads).
public struct Group8<A>
{
    public vector<A, 4> lo;
    public vector<A, 4> hi;
}

// the generic even/odd dequant the builtin dtypes share: two wide loads and
// compile-time component picks (no loops - slangc does not unroll, so a
// per-element loop turns into a runtime loop over scratch memory)
public Group8<T.Accum> accumGroup8Generic<T : ITorchVulkan>(T* p, uint64_t group_index)
{
    vector<T.Accum, 4> xlo = wideLoad<T, T.Accum, 4>(p, 2 * group_index);
    vector<T.Accum, 4> xhi = wideLoad<T, T.Accum, 4>(p, 2 * group_index + 1);
    Group8<T.Accum> r;
    r.lo = vector<T.Accum, 4>(xlo[0], xlo[2], xhi[0], xhi[2]);
    r.hi = vector<T.Accum, 4>(xlo[1], xlo[3], xhi[1], xhi[3]);
    return r;
}

// a whole Group8 into the caller's accumulate type: compile-time picks and
// scalar casts, no loops (slangc does not unroll) - identity-folds when the
// source Accum already is the destination
public Group8<A> castGroup8<T : ITorchVulkan, A : ITorchVulkan>(Group8<T.Accum> g)
{
    Group8<A> r;
    r.lo = vector<A, 4>(castValue<T.Accum, A>(g.lo[0]), castValue<T.Accum, A>(g.lo[1]),
                        castValue<T.Accum, A>(g.lo[2]), castValue<T.Accum, A>(g.lo[3]));
    r.hi = vector<A, 4>(castValue<T.Accum, A>(g.hi[0]), castValue<T.Accum, A>(g.hi[1]),
                        castValue<T.Accum, A>(g.hi[2]), castValue<T.Accum, A>(g.hi[3]));
    return r;
}

public interface IDtypeOps
{
    static This ext_pow(This a, This b);
    // the double-precision pow: the generic float conformance computes half
    // and float32 through fp32 opmath, while the 8-byte case (float64) calls
    // the exact implementation in VulkanDoubleMath
    static This ext_pow_exact(This a, This b);
    static This ext_max(This a, This b);
    static This ext_min(This a, This b);
    static This ext_zero();
    static This ext_one();
    static This ext_lowest();
    static This ext_highest();
    static This ext_neg(This a);
    static This ext_threshold_backward(This grad, This self, This threshold);
    static This ext_add(This a, This b);
    static This ext_sub(This a, This b);
    static This ext_mul(This a, This b);
    static This ext_div(This a, This b);
    static This ext_floor(This a);
    static This ext_ceil(This a);
    static This ext_trunc(This a);
    static This ext_round(This a);
    static This ext_frac(This a);
    static This ext_abs(This a);
    static This ext_sign(This a);
    static This ext_fmax(This a, This b);
    static This ext_fmin(This a, This b);
    static This ext_fmod(This a, This b);
    static This ext_remainder(This a, This b);
    static This ext_floor_divide(This a, This b);
    static bool ext_eq(This a, This b);
    static bool ext_ne(This a, This b);
    static bool ext_lt(This a, This b);
    static bool ext_le(This a, This b);
    static bool ext_gt(This a, This b);
    static bool ext_ge(This a, This b);
    static bool ext_nonzero(This a);
    static bool ext_isnan(This a);
    static This ext_atan2(This a, This b);
    static This ext_exp(This a);
    static This ext_log(This a);
    static This ext_sqrt(This a);
    static This ext_reciprocal(This a);
    static This ext_sin(This a);
    static This ext_cos(This a);
    static This ext_tan(This a);
    static This ext_asin(This a);
    static This ext_acos(This a);
    static This ext_atan(This a);
    static This ext_sinh(This a);
    static This ext_cosh(This a);
    static This ext_tanh(This a);
    static This ext_exp2(This a);
    static This ext_log2(This a);
    static This ext_log10(This a);
    static This ext_expm1(This a);
    static This ext_log1p(This a);
    static This ext_rsqrt(This a);
    static This ext_sigmoid(This a);
    static This ext_asinh(This a);
    static This ext_acosh(This a);
    static This ext_atanh(This a);
    static This ext_deg2rad(This a);
    static This ext_rad2deg(This a);
    static This ext_erf(This a);
    static This ext_erfc(This a);
    static This ext_erfcx(This a);
    static This ext_log_ndtr(This a);
    static This ext_erfinv(This a);
    static This ext_sinc(This a);
    static This ext_entr(This a);
    static This ext_lgamma(This a);
    static This ext_digamma(This a);
    static This ext_i0(This a);
    static This ext_i1(This a);
    static This ext_i0e(This a);
    static This ext_i1e(This a);
    static This ext_hypot(This a, This b);
    static This ext_xlogy(This a, This b);
    static This ext_logaddexp(This a, This b);
    static This ext_logaddexp2(This a, This b);
    static This ext_gelu(This a);
}

/*
 * Reproduce the x86 cvttss2si/cvttsd2si semantics the CPU conversion follows:
 * a value outside the target's range, or a NaN, becomes the minimum signed
 * value instead of saturating (or producing 0). The smaller int/uint dtypes
 * convert through this int32, so a negative float wraps into the unsigned
 * types exactly like on the CPU (-1.5 -> uint8 255, -2.0 -> uint8 254, and
 * 3.4e38 -> int8/uint8/int16 0 because the 32-bit intermediate overflows to
 * INT32_MIN). GPU conversion units saturate or clamp instead.
 */
int32_t cvt_f32_i32_x86(float v)
{
    if (isnan(v) || v >= 2147483648.0f || v < -2147483648.0f) return int32_t(0x80000000u);
    return int32_t(v);
}

int32_t cvt_f64_i32_x86(double v)
{
    if (isnan(v) || v >= 2147483648.0f || v < -2147483648.0f) return int32_t(0x80000000u);
    return int32_t(v);
}

int64_t cvt_f32_i64_x86(float v)
{
    if (isnan(v) || v >= 9223372036854775808.0f || v < -9223372036854775808.0f) return int64_t(uint64_t(0x80000000u) << 32);
    return int64_t(v);
}

int64_t cvt_f64_i64_x86(double v)
{
    if (isnan(v) || v >= 9223372036854775808.0f || v < -9223372036854775808.0f) return int64_t(uint64_t(0x80000000u) << 32);
    return int64_t(v);
}

public extension int64_t : ITorchVulkan
{
    public typealias Accum = int64_t;
    public int64_t toAccum() { return this; }
    public static int64_t fromAccum(int64_t v) { return v; }

    public typealias Wide = int64_t;
    public int64_t widen() { return this; }
    public static int64_t castFromI64(int64_t v) { return v; }
    public static int64_t castFromU64(uint64_t v) { return int64_t(v); }
    public static int64_t castFromF32(float v) { return cvt_f32_i64_x86(v); }
    public static int64_t castFromF64(double v) { return cvt_f64_i64_x86(v); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = int64_t;
    public static Accum accumFromRaw(int64_t raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public int64_t toVec() { return this; }
    public static int64_t fromVec(int64_t raw) { return raw; }
    public static Group8<Accum> accumGroup8(int64_t* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension int32_t : ITorchVulkan
{
    public typealias Accum = int32_t;
    public int32_t toAccum() { return this; }
    public static int32_t fromAccum(int32_t v) { return v; }

    public typealias Wide = int64_t;
    public int64_t widen() { return int64_t(this); }
    public static int32_t castFromI64(int64_t v) { return int32_t(v); }
    public static int32_t castFromU64(uint64_t v) { return int32_t(v); }
    public static int32_t castFromF32(float v) { return cvt_f32_i32_x86(v); }
    public static int32_t castFromF64(double v) { return cvt_f64_i32_x86(v); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = int32_t;
    public static Accum accumFromRaw(int32_t raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public int32_t toVec() { return this; }
    public static int32_t fromVec(int32_t raw) { return raw; }
    public static Group8<Accum> accumGroup8(int32_t* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension int16_t : ITorchVulkan
{
    public typealias Accum = int16_t;
    public int16_t toAccum() { return this; }
    public static int16_t fromAccum(int16_t v) { return v; }

    public typealias Wide = int64_t;
    public int64_t widen() { return int64_t(this); }
    public static int16_t castFromI64(int64_t v) { return int16_t(v); }
    public static int16_t castFromU64(uint64_t v) { return int16_t(v); }
    public static int16_t castFromF32(float v) { return int16_t(cvt_f32_i32_x86(v)); }
    public static int16_t castFromF64(double v) { return int16_t(cvt_f64_i32_x86(v)); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = int16_t;
    public static Accum accumFromRaw(int16_t raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public int16_t toVec() { return this; }
    public static int16_t fromVec(int16_t raw) { return raw; }
    public static Group8<Accum> accumGroup8(int16_t* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension int8_t : ITorchVulkan
{
    public typealias Accum = int8_t;
    public int8_t toAccum() { return this; }
    public static int8_t fromAccum(int8_t v) { return v; }

    public typealias Wide = int64_t;
    public int64_t widen() { return int64_t(this); }
    public static int8_t castFromI64(int64_t v) { return int8_t(v); }
    public static int8_t castFromU64(uint64_t v) { return int8_t(v); }
    public static int8_t castFromF32(float v) { return int8_t(cvt_f32_i32_x86(v)); }
    public static int8_t castFromF64(double v) { return int8_t(cvt_f64_i32_x86(v)); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = int8_t;
    public static Accum accumFromRaw(int8_t raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public int8_t toVec() { return this; }
    public static int8_t fromVec(int8_t raw) { return raw; }
    public static Group8<Accum> accumGroup8(int8_t* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension uint64_t : ITorchVulkan
{
    public typealias Accum = uint64_t;
    public uint64_t toAccum() { return this; }
    public static uint64_t fromAccum(uint64_t v) { return v; }

    public typealias Wide = uint64_t;
    public uint64_t widen() { return this; }
    public static uint64_t castFromI64(int64_t v) { return uint64_t(v); }
    public static uint64_t castFromU64(uint64_t v) { return v; }
    public static uint64_t castFromF32(float v) { return uint64_t(cvt_f32_i64_x86(v)); }
    public static uint64_t castFromF64(double v) { return uint64_t(cvt_f64_i64_x86(v)); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = uint64_t;
    public static Accum accumFromRaw(uint64_t raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public uint64_t toVec() { return this; }
    public static uint64_t fromVec(uint64_t raw) { return raw; }
    public static Group8<Accum> accumGroup8(uint64_t* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension uint32_t : ITorchVulkan
{
    public typealias Accum = uint32_t;
    public uint32_t toAccum() { return this; }
    public static uint32_t fromAccum(uint32_t v) { return v; }

    public typealias Wide = uint64_t;
    public uint64_t widen() { return uint64_t(this); }
    public static uint32_t castFromI64(int64_t v) { return uint32_t(v); }
    public static uint32_t castFromU64(uint64_t v) { return uint32_t(v); }
    public static uint32_t castFromF32(float v) { return uint32_t(cvt_f32_i32_x86(v)); }
    public static uint32_t castFromF64(double v) { return uint32_t(cvt_f64_i32_x86(v)); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = uint32_t;
    public static Accum accumFromRaw(uint32_t raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public uint32_t toVec() { return this; }
    public static uint32_t fromVec(uint32_t raw) { return raw; }
    public static Group8<Accum> accumGroup8(uint32_t* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension uint16_t : ITorchVulkan
{
    public typealias Accum = uint16_t;
    public uint16_t toAccum() { return this; }
    public static uint16_t fromAccum(uint16_t v) { return v; }

    public typealias Wide = uint64_t;
    public uint64_t widen() { return uint64_t(this); }
    public static uint16_t castFromI64(int64_t v) { return uint16_t(v); }
    public static uint16_t castFromU64(uint64_t v) { return uint16_t(v); }
    public static uint16_t castFromF32(float v) { return uint16_t(cvt_f32_i32_x86(v)); }
    public static uint16_t castFromF64(double v) { return uint16_t(cvt_f64_i32_x86(v)); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = uint16_t;
    public static Accum accumFromRaw(uint16_t raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public uint16_t toVec() { return this; }
    public static uint16_t fromVec(uint16_t raw) { return raw; }
    public static Group8<Accum> accumGroup8(uint16_t* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension uint8_t : ITorchVulkan
{
    public typealias Accum = uint8_t;
    public uint8_t toAccum() { return this; }
    public static uint8_t fromAccum(uint8_t v) { return v; }

    public typealias Wide = uint64_t;
    public uint64_t widen() { return uint64_t(this); }
    public static uint8_t castFromI64(int64_t v) { return uint8_t(v); }
    public static uint8_t castFromU64(uint64_t v) { return uint8_t(v); }
    public static uint8_t castFromF32(float v) { return uint8_t(cvt_f32_i32_x86(v)); }
    public static uint8_t castFromF64(double v) { return uint8_t(cvt_f64_i32_x86(v)); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = uint8_t;
    public static Accum accumFromRaw(uint8_t raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public uint8_t toVec() { return this; }
    public static uint8_t fromVec(uint8_t raw) { return raw; }
    public static Group8<Accum> accumGroup8(uint8_t* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension double : ITorchVulkan
{
    public typealias Accum = double;
    public double toAccum() { return this; }
    public static double fromAccum(double v) { return v; }

    public typealias Wide = double;
    public double widen() { return this; }
    public static double castFromI64(int64_t v) { return double(v); }
    public static double castFromU64(uint64_t v) { return double(v); }
    public static double castFromF32(float v) { return f32_to_f64_exact(v); }
    public static double castFromF64(double v) { return v; }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = double;
    public static Accum accumFromRaw(double raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public double toVec() { return this; }
    public static double fromVec(double raw) { return raw; }
    public static Group8<Accum> accumGroup8(double* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension float : ITorchVulkan
{
    public typealias Accum = float;
    public float toAccum() { return this; }
    public static float fromAccum(float v) { return v; }

    public typealias Wide = float;
    public float widen() { return this; }
    public static float castFromI64(int64_t v) { return float(v); }
    public static float castFromU64(uint64_t v) { return float(v); }
    public static float castFromF32(float v) { return v; }
    public static float castFromF64(double v) { return f64_to_f32_exact(v); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = float;
    public static Accum accumFromRaw(float raw) { return raw; } // the 4-byte+ dtypes keep the identity load
    public float toVec() { return this; }
    public static float fromVec(float raw) { return raw; }
    public static Group8<Accum> accumGroup8(float* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension half : ITorchVulkan
{
    // accumulate in float32
    public typealias Accum = float;
    public float toAccum() { return float(this); }
    public static half fromAccum(float v) { return half(v); }

    public typealias Wide = float;
    public float widen() { return float(this); }
    public static half castFromI64(int64_t v) { return half(v); }
    public static half castFromU64(uint64_t v) { return half(v); }
    public static half castFromF32(float v) { return half(v); }
    public static half castFromF64(double v) { return half(v); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = half;
    public static Accum accumFromRaw(half raw) { return raw; }
    public half toVec() { return this; }
    public static half fromVec(half raw) { return raw; }
    public static Group8<Accum> accumGroup8(half* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

public extension BFloat16 : ITorchVulkan
{
    public typealias Accum = float;
    public float toAccum() { return float(this); }
    public static BFloat16 fromAccum(float v) { return BFloat16(v); }

    // bfloat16 converts natively only to and from float32, so everything else goes through it
    public typealias Wide = float;
    public float widen() { return float(this); }
    public static BFloat16 castFromI64(int64_t v) { return BFloat16(float(v)); }
    public static BFloat16 castFromU64(uint64_t v) { return BFloat16(float(v)); }
    public static BFloat16 castFromF32(float v) { return BFloat16(v); }
    public static BFloat16 castFromF64(double v) { return BFloat16(float(v)); }
    // the raw element the wide loads move: the dtype itself; a wide load
    // therefore stays exactly the vector<T, VW> read it always was
    public typealias Vec = BFloat16;
    public static Accum accumFromRaw(BFloat16 raw) { return raw.toAccum(); }
    public BFloat16 toVec() { return this; }
    public static BFloat16 fromVec(BFloat16 raw) { return raw; }
    public static Group8<Accum> accumGroup8(BFloat16* p, uint64_t g) { return accumGroup8Generic(p, g); }
}

// Double-precision math. SPIR-V's GLSL.std.450 extended instructions have no
// 64-bit exp/log/pow/trig, so float64 computes all of them from two Chebyshev
// interpolants (fit with mpmath against a double-rounding-free reference —
// Chebyshev-Lobatto interpolation at 128 nodes, truncated to the terms that
// still matter; measured on the full pipeline in f64, which mirrors the GPU
// bit for bit because RADV's f64 mul/add are exact: exp2_f fits to 0.33 ulp
// of 2^f, log2_g to 0.6 ulp of g with the coefficients double-rounded, and
// the complete log2 lands within 2.3 ulp / 0.26 median over the whole
// normal range):
//   log2_g(u) ~ g(t) on t in [0,1], u = 2t-1
//   exp2_f(u) ~ 2^f on f in [0,1), u = 2f-1
// exp/exp2/expm1/log/log2/log10/log1p/pow and the hyperbolics compose from
// these plus the exact base-2 decomposition. Slang parses float literals
// (decimal and hex) at fp32 precision, so every coefficient travels as its
// exact double bits through asdouble(lo, hi).
static const uint2 TORCHVULKAN_LOG2_G_C[24] =
{
    uint2(0x2BC88338u, 0x3FF31F68u),
    uint2(0x0BB2B5F7u, 0xBFCBE471u),
    uint2(0x9CE94EEDu, 0x3F9A516Du),
    uint2(0x15C497BCu, 0xBF6B9A30u),
    uint2(0x1DA4469Fu, 0x3F3EB130u),
    uint2(0xA9024142u, 0xBF11B676u),
    uint2(0xD95E8FBEu, 0x3EE4FB6Bu),
    uint2(0x935C73B9u, 0xBEB955C7u),
    uint2(0x3BDE7730u, 0x3E8F0B4Du),
    uint2(0x5365019Fu, 0xBE633E2Bu),
    uint2(0xD67CE10Au, 0x3E381522u),
    uint2(0x7AACA017u, 0xBE0E6088u),
    uint2(0xBD3AC75Du, 0x3DE3491Bu),
    uint2(0x17C7E34Cu, 0xBDB8A066u),
    uint2(0x82D629F4u, 0x3D8F99C3u),
    uint2(0xE8E7CB49u, 0xBD645C8Au),
    uint2(0xBFD415C8u, 0x3D3A568Bu),
    uint2(0x789A3E81u, 0xBD11175Fu),
    uint2(0x09AC8260u, 0x3CE63F76u),
    uint2(0x46E61844u, 0xBCBD09B1u),
    uint2(0xBFC6AADDu, 0x3C92FEF4u),
    uint2(0x17BBC498u, 0xBC68E876u),
    uint2(0x14CBB63Bu, 0x3C405CE4u),
    uint2(0xDF50F873u, 0xBC1589B9u),
};

static const uint2 TORCHVULKAN_EXP2_F_C[15] =
{
    uint2(0x19D74EE7u, 0x3FF74FDFu),
    uint2(0x8B0C5315u, 0x3FDFD772u),
    uint2(0x02704D46u, 0x3FA5F616u),
    uint2(0xE470D953u, 0x3F643EF5u),
    uint2(0x1810798Au, 0x3F1C0659u),
    uint2(0xF5953F2Cu, 0x3ECF0CA7u),
    uint2(0x5999D524u, 0x3E7CACDFu),
    uint2(0x2BB73597u, 0x3E26B417u),
    uint2(0x13CBD0F0u, 0x3DCF75E9u),
    uint2(0x9D36E333u, 0x3D73609Bu),
    uint2(0x35AFAF60u, 0x3D157BFDu),
    uint2(0xD0D6F54Bu, 0x3CB5A7E7u),
    uint2(0xB68B32E5u, 0x3C5402ABu),
    uint2(0x840A971Bu, 0x3BF11173u),
    uint2(0xE9FDD8E5u, 0x3B8B09B0u),
};

// Bit-exact widening/narrowing between float32 and float64. RADV's OpFConvert
// flushes subnormals in BOTH directions (1e-40f -> 0.0, a f64 result of
// min_normal/3 -> 0.0), so every conversion that can meet a subnormal goes
// through the bit patterns here. NaNs keep their sign and (for f64 -> f32,
// like the x86 cvtsd2ss) their payload's top bits, forced quiet.
double f32_to_f64_exact(float v)
{
    uint u = asuint(v);
    uint s = (u >> 31) << 31;
    uint exp = (u >> 23) & 0xFF;
    uint man = u & 0x7FFFFF;
    if (exp == 0xFF)
    {
        uint lo = (man & 7u) << 29;
        return asdouble(lo, s | 0x7FF00000u | (man >> 3));
    }
    if (exp != 0)
    {
        // 23 fraction bits sit at f64 positions 51..29: the top 20 go to the
        // high word, the low 3 stay in the low word (asdouble takes (lo, hi)).
        uint lo = (man & 7u) << 29;
        return asdouble(lo, s | (uint32_t(uint(exp) - 127 + 1023) << 20) | (man >> 3));
    }
    if (man == 0) return asdouble(0u, s);  // +-0
    // subnormal: value = man * 2^-149 = (1.f) * 2^(b - 149) with b the top bit
    uint msk = man;
    int b = 0;
    [loop] while (msk > 1u) { msk >>= 1; b++; }
    uint rem = man - (1u << b);
    int sh = 52 - b;
    uint f_lo, f_hi;
    if (sh >= 32) { f_hi = rem << (sh - 32); f_lo = 0; }
    else          { f_hi = rem >> (32 - sh); f_lo = rem << sh; }
    return asdouble(f_lo, s | (uint32_t(uint(b) - 149 + 1023) << 20) | f_hi);
}

float f64_to_f32_exact(double v)
{
    uint lo, hi;
    asuint(v, lo, hi);
    uint s = (hi >> 31) << 31;
    uint E = (hi >> 20) & 0x7FF;
    uint64_t man = (uint64_t(hi & 0xFFFFFu) << 32) | lo;
    if (E == 0x7FF)
    {
        if (man == 0) return asfloat(s | 0x7F800000u);
        return asfloat(s | 0x7F800000u | ((uint32_t(man >> 29) | 0x400000u) & 0x7FFFFFu));
    }
    if (E == 0) return asfloat(s);  // every f64 subnormal is far below 2^-149: rounds to +-0
    int e = int(E) - 1023;
    if (e >= -126)
    {
        uint r = uint32_t(man >> 29);                                  // top 23 fraction bits
        uint g = uint32_t(man >> 28) & 1u;                             // round bit
        uint sticky = (man & 0x0FFFFFFFu) != 0 ? 1u : 0u;             // bits 27..0
        if (g == 1u && (sticky == 1u || (r & 1u) == 1u)) r++;
        if (r == 0x800000u) { r = 0; e++; }
        if (e >= 128) return asfloat(s | 0x7F800000u);
        return asfloat(s | (uint32_t(uint(e) + 127) << 23) | r);
    }
    // f32 subnormal: m = round((2^52 + man) * 2^(e + 97)) in units of 2^-149
    int shift = -(e + 97);
    if (shift > 53) return asfloat(s);  // sig < 2^53, so sig >> shift is 0 and the round bit is 0
    uint64_t sig = man | (uint64_t(1) << 52);
    uint64_t m = sig >> shift;
    uint64_t g64 = (sig >> (shift - 1)) & 1u;
    uint64_t sticky64 = (sig & ((uint64_t(1) << (shift - 1)) - 1)) != 0 ? 1u : 0u;
    if (g64 == 1u && (sticky64 == 1u || (m & 1u) == 1u)) m++;
    if (m == 0x800000u) return asfloat(s | (1u << 23));  // round-up carried into the hidden bit
    return asfloat(s | uint32_t(m));
}

// fp64 division on RADV: the driver loses a NaN divisor (1/NaN -> 0), flushes
// a subnormal divisor's register (1e-320/1e-320 -> inf) and flushes the
// reciprocal of a divisor above 2^1022 (1e300 / 1.8e308 -> 0). Subnormal
// RESULTS survive, so every unusual divisor is routed through explicit
// handling or exact power-of-two scaling, and plain results divide raw.
double f64_divide_safe(double a, double b)
{
    uint alo, ahi, blo, bhi;
    asuint(a, alo, ahi);
    asuint(b, blo, bhi);
    uint eb = (bhi >> 20) & 0x7FF;
    uint ea = (ahi >> 20) & 0x7FF;
    uint qs = ((ahi ^ bhi) & 0x80000000u) >> 31;  // sign of the quotient
    if (eb == 0x7FF || ea == 0x7FF)
    {
        if (isnan(a) || isnan(b)) return asdouble(0u, 0x7FF80000u);
        if (isinf(a) && isinf(b)) return asdouble(0u, 0x7FF80000u);
        if (isinf(b)) return asdouble(0u, qs << 31);                       // finite / +-inf
        return asdouble(0u, (qs << 31) | 0x7FF00000u);                     // +-inf / finite
    }
    if (eb == 0)
    {
        if (blo == 0 && (bhi & 0x7FFFFFFFu) == 0)
        {
            if (a == 0.0 || isnan(a)) return asdouble(0u, 0x7FF80000u);    // 0/0
            return asdouble(0u, (qs << 31) | 0x7FF00000u);                 // x/0
        }
        if (ea == 0) { a *= 0x1p54; b *= 0x1p54; return a / b; }           // scales cancel
        b *= 0x1p54;
        return (a / b) * asdouble(0u, uint32_t((1023 + 54) << 20));          // * 2^54, exact
    }
    if (ea == 0) return a / b;  // subnormal dividend, normal divisor: results survive
    // both normal: the divisor's reciprocal may be subnormal (1e300 / 1.8e308),
    // so divide by the divisor scaled into [1, 2) and correct by an exact
    // power of two (2^-1023 itself is built from the subnormal bit layout)
    int e_b = int(eb) - 1023;
    bhi = (bhi & 0x800FFFFFu) | (1023u << 20);
    double q0 = a / asdouble(blo, bhi);
    int se = -e_b;
    if (se >= -1022) return q0 * asdouble(0u, uint32_t(se + 1023) << 20);
    int kk = 1074 + se;                                                   // 0..51
    uint slo = (kk < 32) ? (1u << kk) : 0;
    uint shi = (kk < 32) ? 0 : (1u << (kk - 32));
    return q0 * asdouble(slo, shi);
}

public struct VulkanDoubleMath
{
    static double log2_g(double u)
    {
        double b1 = 0.0, b2 = 0.0, b;
        [unroll] for (int k = 23; k >= 1; k--)
        {
            b = asdouble(TORCHVULKAN_LOG2_G_C[k].x, TORCHVULKAN_LOG2_G_C[k].y) + 2.0 * u * b1 - b2;
            b2 = b1;
            b1 = b;
        }
        return asdouble(TORCHVULKAN_LOG2_G_C[0].x, TORCHVULKAN_LOG2_G_C[0].y) + u * b1 - b2;
    }

    static double exp2_f(double u)
    {
        double b1 = 0.0, b2 = 0.0, b;
        [unroll] for (int k = 14; k >= 1; k--)
        {
            b = asdouble(TORCHVULKAN_EXP2_F_C[k].x, TORCHVULKAN_EXP2_F_C[k].y) + 2.0 * u * b1 - b2;
            b2 = b1;
            b1 = b;
        }
        return asdouble(TORCHVULKAN_EXP2_F_C[0].x, TORCHVULKAN_EXP2_F_C[0].y) + u * b1 - b2;
    }

    // 2^k for k in [-1023, 1023] - exact by construction. 2^-1023 is a
    // subnormal: exponent field 0 with only the top mantissa bit (an exponent
    // field of 0 in the low word would make it 0.0 and break the log2
    // reduction of x >= 2^1023, where the mantissa is scaled back by 2^-e2)
    static double pow2(int k)
    {
        return asdouble(0u, k == -1023 ? 0x80000u : uint32_t(k + 1023) << 20);
    }

    // slang's asuint(double) is ambiguous, so the log2 side decomposes the
    // base with an exact binary search over powers of two: every multiply and
    // compare below is exact, so t lands in [0, 1) bit-identically
    static int ilog2_exact(double base)
    {
        int lo = -1023;
        int hi = 1024;
        while (hi - lo > 1)
        {
            int mid = (lo + hi) >> 1;
            if (base >= pow2(mid)) lo = mid; else hi = mid;
        }
        return lo;
    }

    // the shared tail of exp2: y decomposed into an integer power of two and a
    // fraction, 2^f from exp2_f, then one exact scale by 2^k. The subnormal
    // range goes through a normal factor times the minimum subnormal
    // (asdouble(1u, 0u) = 2^-1074: the bit pattern lives in the LOW word — a
    // literal would be parsed at fp32 and underflow to zero), which keeps both
    // multiplies IEEE-correct: the result is the round-to-nearest of p * 2^k.
    static double exp2_core(double y)
    {
        if (isnan(y)) return y;
        if (y <= -1075.0) return 0.0;      // includes -inf; 2^-1075 itself ties to 0
        if (y >= 1024.0) return 1.0 / 0.0; // includes +inf
        double kk = floor(y);
        double f = y - kk;
        int k = int(kk);
        // y just below an integer: y - floor(y) rounds UP to 1.0 (the
        // remainder is under half an ulp of 1), which would evaluate the
        // exp2_f polynomial at its worst-fit endpoint u = 1; the exact
        // reassociation is 2^(k+1), whose remainder rounds to 1.0 for every
        // such y - exp(-1e-320) comes out 1.0, matching the CPU bit for bit
        if (f == 1.0) return (k + 1 >= -1022) ? pow2(k + 1) : pow2(k + 1 + 1074) * asdouble(1u, 0u);
        if (f == 0.0) return (k >= -1022) ? pow2(k) : pow2(k + 1074) * asdouble(1u, 0u);
        double p = exp2_f(2.0 * f - 1.0);
        if (k >= -1022) return p * pow2(k);
        return p * pow2(k + 1074) * asdouble(1u, 0u);
    }

    public static double exp2(double x) { return exp2_core(x); }

    // exp(x) = 2^(x * log2(e)): the split constant keeps y's error at one
    // rounding of x * LOG2E_HI plus the (exact) correction term
    public static double exp(double x)
    {
        return exp2_core(x * asdouble(0x65200000u, 0x3FF71547u) + x * asdouble(0x00000000u, 0x3DE705FCu));
    }

    // log2(x) = e2 + t * log2(1+t)/t with t = m - 1 in [0,1): the evaluation
    // stays cancellation-free near t = 0, where the plain polynomial in m
    // would lose everything
    public static double log2(double x)
    {
        if (isnan(x)) return x;
        if (x < 0.0) return 0.0 / 0.0;   // NaN (also for -inf, like torch)
        if (x == 0.0) return -1.0 / 0.0; // -inf (also for -0.0)
        if (isinf(x)) return x;
        // x in [0.5, 1): the decomposition below lands on e2 = -1 with
        // t -> 1, and -1 + t*g cancels everything but the last bits (the
        // result is 1.4e-10 for x = 1-1e-10). log1p_series(x - 1) is
        // Sterbenz-exact in the argument and the atanh series keeps every
        // bit of it; the series tail is used directly so the call graph
        // stays acyclic (log1p's out-of-range branch calls back into log)
        if (x < 1.0 && x >= 0.5) return log1p_series(x - 1.0) * asdouble(0x652B82FEu, 0x3FF71547u);
        int shift = 0;
        if (x < pow2(-1022))
        {
            // subnormal: scale into the normal range first
            x *= 0x1p54;
            shift = 54;
        }
        int e2 = ilog2_exact(x);
        double t = x * pow2(-e2) - 1.0;
        return double(e2 - shift) + t * log2_g(2.0 * t - 1.0);
    }

    public static double log(double x) { return log2(x) * asdouble(0xFEFA39EFu, 0x3FE62E42u); }
    public static double log10(double x) { return log2(x) * asdouble(0x509F79FFu, 0x3FD34413u); }

    // a Taylor series below 0.5, where exp(x) - 1 cancels
    public static double expm1(double x)
    {
        if (abs(x) >= 0.5) return exp(x) - 1.0;
        // x * (1 + x/2! + x^2/3! + ...), Horner from 1/18!; every coefficient
        // is its exact double bits (slang parses the literals at fp32)
        double p = asdouble(0x63B97D97u, 0x3CA68278u); // 1/18!
        p = asdouble(0x7030AD4Au, 0x3CE952C7u) + x * p; // 1/17!
        p = asdouble(0xE733B81Fu, 0x3D2AE7F3u) + x * p; // 1/16!
        p = asdouble(0xE733B81Fu, 0x3D6AE7F3u) + x * p; // 1/15!
        p = asdouble(0xA8C07C9Du, 0x3DA93974u) + x * p; // 1/14!
        p = asdouble(0x13A86D09u, 0x3DE61246u) + x * p; // 1/13!
        p = asdouble(0xEFF8D898u, 0x3E21EED8u) + x * p; // 1/12!
        p = asdouble(0x67F544E4u, 0x3E5AE645u) + x * p; // 1/11!
        p = asdouble(0xB7789F5Cu, 0x3E927E4Fu) + x * p; // 1/10!
        p = asdouble(0xA556C734u, 0x3EC71DE3u) + x * p; // 1/9!
        p = asdouble(0x1A01A01Au, 0x3EFA01A0u) + x * p; // 1/8!
        p = asdouble(0x1A01A01Au, 0x3F2A01A0u) + x * p; // 1/7!
        p = asdouble(0x16C16C17u, 0x3F56C16Cu) + x * p; // 1/6!
        p = asdouble(0x11111111u, 0x3F811111u) + x * p; // 1/5!
        p = asdouble(0x55555555u, 0x3FA55555u) + x * p; // 1/4!
        p = asdouble(0x55555555u, 0x3FC55555u) + x * p; // 1/3!
        p = asdouble(0x00000000u, 0x3FE00000u) + x * p; // 1/2!
        p = 1.0 + x * p;
        return x * p;
    }

    // log1p(x) = 2 atanh(s) with s = x / (2 + x): exact in form, and the odd
    // series in s stays accurate down to x = 0, where log(1 + x) would round
    // the argument to 1 and return 0
    public static double log1p(double x)
    {
        if (isnan(x)) return x;
        if (x < -1.0) return 0.0 / 0.0;  // NaN
        if (x == -1.0) return -1.0 / 0.0;
        if (isinf(x)) return x;
        if (x < -0.25 || x > 0.4) return log(1.0 + x);
        return log1p_series(x);
    }

    // the 2 atanh(s) series alone, no range dispatch: the shared tail of
    // log1p and of log2's x in [0.5, 1) branch. Splitting it out keeps the
    // call graph acyclic - log2 -> log1p -> log -> log2 would otherwise be
    // an infinite runtime recursion for x in [0.5, 0.75), which slang's
    // recursion check rightly rejects
    static double log1p_series(double x)
    {
        double s = x / (2.0 + x);
        double s2 = s * s;
        // 1/1 + s2*(1/3 + s2*(1/5 + ...)), Horner from 1/29
        double p = asdouble(0x611A7B96u, 0x3FA1A7B9u); // 1/29
        p = asdouble(0xBDA12F68u, 0x3FA2F684u) + s2 * p; // 1/27
        p = asdouble(0x47AE147Bu, 0x3FA47AE1u) + s2 * p; // 1/25
        p = asdouble(0x590B2164u, 0x3FA642C8u) + s2 * p; // 1/23
        p = asdouble(0x18618618u, 0x3FA86186u) + s2 * p; // 1/21
        p = asdouble(0xBCA1AF28u, 0x3FAAF286u) + s2 * p; // 1/19
        p = asdouble(0x1E1E1E1Eu, 0x3FAE1E1Eu) + s2 * p; // 1/17
        p = asdouble(0x11111111u, 0x3FB11111u) + s2 * p; // 1/15
        p = asdouble(0x13B13B14u, 0x3FB3B13Bu) + s2 * p; // 1/13
        p = asdouble(0x745D1746u, 0x3FB745D1u) + s2 * p; // 1/11
        p = asdouble(0x1C71C71Cu, 0x3FBC71C7u) + s2 * p; // 1/9
        p = asdouble(0x92492492u, 0x3FC24924u) + s2 * p; // 1/7
        p = asdouble(0x9999999Au, 0x3FC99999u) + s2 * p; // 1/5
        p = asdouble(0x55555555u, 0x3FD55555u) + s2 * p; // 1/3
        p = 1.0 + s2 * p;
        return 2.0 * s * p;
    }

    // (expm1(x) - expm1(-x)) / 2: each side is accurate on its own, so the
    // small-x cancellation that sinh(x) = (exp(x) - exp(-x))/2 suffers never
    // happens
    public static double sinh(double x) { return 0.5 * (expm1(x) - expm1(-x)); }

    public static double cosh(double x) { return 0.5 * (exp(x) + exp(-x)); }

    // expm1(2x) / (expm1(2x) + 2): stable at both ends; beyond +-20 the true
    // value rounds to +-1
    public static double tanh(double x)
    {
        if (x > 20.0) return 1.0;
        if (x < -20.0) return -1.0;
        double e = expm1(2.0 * x);
        return e / (e + 2.0);
    }

    public static double atanh(double x) { return 0.5 * log1p(2.0 * x / (1.0 - x)); }

    public static double asinh(double x)
    {
        double ax = abs(x);
        if (isinf(ax)) return x;
        double r;
        // 2^512: x*x would overflow past this, so the form is log(2x)
        if (ax > pow2(512)) r = log(ax) + asdouble(0xFEFA39EFu, 0x3FE62E42u);
        else r = log(ax + sqrt(ax * ax + 1.0));
        return x < 0.0 ? -r : r;
    }

    public static double acosh(double x)
    {
        if (isnan(x)) return x;
        if (x < 1.0) return 0.0 / 0.0;  // NaN (torch semantics below the domain)
        if (isinf(x)) return x;
        if (x > pow2(512)) return log(x) + asdouble(0xFEFA39EFu, 0x3FE62E42u);  // log(2x)
        // (x-1)(x+1) instead of x*x - 1: exact near the domain edge, where
        // x*x - 1 cancels
        return log(x + sqrt((x - 1.0) * (x + 1.0)));
    }

    // base^exp for base > 0 (ext_pow routes everything else). log2(base) via
    // the exact decomposition, the product through exp2_core.
    public static double pow(double base, double exp)
    {
        if (base == double(1.0) / double(0.0))
        {
            if (exp > double(0.0)) return base;
            if (exp < double(0.0)) return double(0.0);
            return double(1.0);
        }
        int shift = 0;
        if (base < pow2(-1022))
        {
            // subnormal: scale into the normal range first
            base *= 0x1p54;
            shift = 54;
        }
        int e2 = ilog2_exact(base);
        double t = base * pow2(-e2) - 1.0;
        double l = double(e2 - shift) + t * log2_g(2.0 * t - 1.0);
        return exp2_core(exp * l);
    }

    // ---- circular trigonometry for float64 ---------------------------------
    // The native sin/cos/tan route their argument through fp32 (and the f32
    // intrinsic's reduction is meaningless past ~1e4), so the f64 path does its
    // own Payne-Hanek reduction against 2/pi held to 1280 fraction bits, then
    // plain Taylor series on the reduced value (|r| <= pi/4 keeps 10 terms
    // under 1e-19). Test grids reach 1e20 and the reference tolerance is
    // 1.3e-6 relative; this path holds ~1e-16.

    // 2/pi: word j holds fraction bits 32j+1 .. 32j+32, bit 1 of 2/pi is the
    // top bit of word 0. Cross-checked against two independent high-precision
    // computations of 2/pi (integer and decimal Machin series).
    static const uint2 TORCHVULKAN_INVPIO2[40] = {
        uint2(0xA2F9836Eu, 0x4E441529u),
        uint2(0xFC2757D1u, 0xF534DDC0u),
        uint2(0xDB629599u, 0x3C439041u),
        uint2(0xFE5163ABu, 0xDEBBC561u),
        uint2(0xB7246E3Au, 0x424DD2E0u),
        uint2(0x06492EEAu, 0x09D1921Cu),
        uint2(0xFE1DEB1Cu, 0xB129A73Eu),
        uint2(0xE88235F5u, 0x2EBB4484u),
        uint2(0xE99C7026u, 0xB45F7E41u),
        uint2(0x3991D639u, 0x835339F4u),
        uint2(0x9C845F8Bu, 0xBDF9283Bu),
        uint2(0x1FF897FFu, 0xDE05980Fu),
        uint2(0xEF2F118Bu, 0x5A0A6D1Fu),
        uint2(0x6D367ECFu, 0x27CB09B7u),
        uint2(0x4F463F66u, 0x9E5FEA2Du),
        uint2(0x7527BAC7u, 0xEBE5F17Bu),
        uint2(0x3D0739F7u, 0x8A5292EAu),
        uint2(0x6BFB5FB1u, 0x1F8D5D08u),
        uint2(0x56033046u, 0xFC7B6BABu),
        uint2(0xF0CFBC20u, 0x9AF4361Du),
        uint2(0xA9E39161u, 0x5EE61B08u),
        uint2(0x6599855Fu, 0x14A06840u),
        uint2(0x8DFFD880u, 0x4D732731u),
        uint2(0x06061556u, 0xCA73A8C9u),
        uint2(0x60E27BC0u, 0x8C6B47C4u),
        uint2(0x19C367CDu, 0xDCE8092Au),
        uint2(0x8359C476u, 0x8B961CA6u),
        uint2(0xDDAF44D1u, 0x5719053Eu),
        uint2(0xA5FF0705u, 0x3F7E33E8u),
        uint2(0x32C2DE4Fu, 0x98327DBBu),
        uint2(0xC33D26EFu, 0x6B1E5EF8u),
        uint2(0x9F3A1F35u, 0xCAF27F1Du),
        uint2(0x87F12190u, 0x7C7C246Au),
        uint2(0xFA6ED577u, 0x2D30433Bu),
        uint2(0x15C614B5u, 0x9D19C3C2u),
        uint2(0xC4AD414Du, 0x2C5D000Cu),
        uint2(0x467D862Du, 0x71E39AC6u),
        uint2(0x9B006233u, 0x7CD2B497u),
        uint2(0xA7B4D555u, 0x37F63ED7u),
        uint2(0x1810A3FCu, 0x764D2A9Du),
    };

    // x is finite, normal and |x| >= pi/4: sets r = x - n*(pi/2) with |r| <= pi/4
    // and returns n mod 4. The window of 2/pi is the five words ending at
    // word (s+119)>>5: it always contains bit s-1 (the 2^1 contributor) and
    // reaches past bit s+120, so the discarded tail moves the product by less
    // than 2^-66. s <= 1 pads the missing top words with zeros, which is exact
    // because 2/pi has no bits at or below position 0.
    static int rem_pio2(double x, out double r)
    {
        uint lo, hi;
        asuint(x, lo, hi);
        int ex = int((hi >> 20) & 0x7FF) - 1023;
        int s = ex - 52;                                  // x = V * 2^s
        uint64_t V = (uint64_t((hi & 0xFFFFFu) | 0x100000u) << 32) | lo;
        uint v0 = uint32_t(V & 0xFFFFFFFFu);
        uint v1 = uint32_t(V >> 32);                        // < 2^21
        int w_last = (s + 119) >> 5;                      // last word of the window
        int i_hi = (w_last << 5) + 32;                    // M4's bit 0 is bit i_hi of 2/pi
        // M4 = the 2/pi window as a 160-bit integer, least significant word
        // first (bit 0 of the window's last word is bit i_hi of 2/pi)
        uint m[5];
        [unroll] for (int j = 0; j < 5; j++)
        {
            int w = w_last - j;
            m[j] = (w < 0) ? 0u : (((w & 1) != 0) ? TORCHVULKAN_INVPIO2[w >> 1].y
                                                  : TORCHVULKAN_INVPIO2[w >> 1].x);
        }
        // P = V * M4, schoolbook over 32-bit words (each partial fits in uint64_t)
        uint P[8];
        uint64_t carry = 0;
        [unroll] for (int k = 0; k < 7; k++)
        {
            uint64_t acc = carry;
            uint64_t h = 0;
            if (k <= 4)
            {
                uint64_t p0 = uint64_t(v0) * uint64_t(m[k]);
                acc += p0 & 0xFFFFFFFFu;
                h += p0 >> 32;
            }
            if (k >= 1 && k <= 5)
            {
                uint64_t p1 = uint64_t(v1) * uint64_t(m[k - 1]);
                acc += p1 & 0xFFFFFFFFu;
                h += p1 >> 32;
            }
            P[k] = uint32_t(acc & 0xFFFFFFFFu);
            carry = h + (acc >> 32);
        }
        // P's bit b carries the weight 2^(b + s - i_hi)
        int b_int = i_hi - s;         // weight 2^0
        int n = 0;
        if (((P[(b_int) >> 5] >> (b_int & 31)) & 1u) != 0u) n |= 1;
        if (((P[(b_int + 1) >> 5] >> ((b_int + 1) & 31)) & 1u) != 0u) n |= 2;
        bool half_up = ((P[(b_int - 1) >> 5] >> ((b_int - 1) & 31)) & 1u) != 0;  // weight 2^-1
        if (half_up) n++;
        // frac_signed = x*2/pi - n in [-0.5, 0.5]: the positive magnitude is
        // frac_raw = x*2/pi - floor(x*2/pi), or 1 - frac_raw after rounding up.
        // 1 - frac_raw lives in the complement of the window bits, so both
        // magnitudes are built from 53 window bits starting at the first set
        // (complemented) bit; bits below the window can move the magnitude by
        // less than 2^-66.
        int top = b_int - 2;
        // scan down to weight 2^-60 for the first set (half_up: first clear)
        // window bit; none means the magnitude is under 2^-60*pi/2 and r = 0
        if (half_up)
        {
            [loop] while (top >= b_int - 60 && ((P[top >> 5] >> (top & 31)) & 1u) != 0u) top--;
        }
        else
        {
            [loop] while (top >= b_int - 60 && ((P[top >> 5] >> (top & 31)) & 1u) == 0u) top--;
        }
        if (top < b_int - 60)
        {
            r = 0.0;
        }
        else
        {
            // magnitude of x*2/pi - n from window bits [top .. top-52]
            // (uint64_t shifts); after rounding up the magnitude is 1 - frac_raw,
            // which lives in the complement of those bits
            int a = top - 52;
            int wa = a >> 5;
            int sa = a & 31;
            uint64_t val = uint64_t(P[wa]) >> sa;
            if (sa > 0)
            {
                val |= uint64_t(P[wa + 1]) << (32 - sa);
                val |= uint64_t(P[wa + 2]) << (64 - sa);
            }
            else
            {
                val |= uint64_t(P[wa + 1]) << 32;
            }
            if (half_up) val = ~val;
            val &= uint64_t(0x1FFFFFFFFFFFFF);
            int E = top + s - i_hi + 1023;
            double f = asdouble(uint32_t(val & 0xFFFFFFFFu),
                                (uint32_t(E) << 20) | (uint32_t(val >> 32) & 0xFFFFFu));
            r = half_up ? -f : f;
        }
        r *= asdouble(0x54442D18u, 0x3FF921FBu);  // pi/2, rounded
        return n & 3;
    }

    // Taylor on |r| <= pi/4; ten terms keep the truncation below 1e-19
    static double sin_poly(double r)
    {
        double t = r * r;
        double p = asdouble(0x46814157u, 0xBC62F49Bu);  // -1/19!
        p = asdouble(0x7030AD4Au, 0x3CE952C7u) + t * p; // 1/17!
        p = asdouble(0xE733B81Fu, 0xBD6AE7F3u) + t * p; // -1/15!
        p = asdouble(0x13A86D09u, 0x3DE61246u) + t * p; // 1/13!
        p = asdouble(0x67F544E4u, 0xBE5AE645u) + t * p; // -1/11!
        p = asdouble(0xA556C734u, 0x3EC71DE3u) + t * p; // 1/9!
        p = asdouble(0x1A01A01Au, 0xBF2A01A0u) + t * p; // -1/7!
        p = asdouble(0x11111111u, 0x3F811111u) + t * p; // 1/5!
        p = asdouble(0x55555555u, 0xBFC55555u) + t * p; // -1/3!
        p = 1.0 + t * p;
        return r * p;
    }

    static double cos_poly(double r)
    {
        double t = r * r;
        double p = asdouble(0x63B97D97u, 0xBCA68278u);  // -1/18!
        p = asdouble(0xE733B81Fu, 0x3D2AE7F3u) + t * p; // 1/16!
        p = asdouble(0xA8C07C9Du, 0xBDA93974u) + t * p; // -1/14!
        p = asdouble(0xEFF8D898u, 0x3E21EED8u) + t * p; // 1/12!
        p = asdouble(0xB7789F5Cu, 0xBE927E4Fu) + t * p; // -1/10!
        p = asdouble(0x1A01A01Au, 0x3EFA01A0u) + t * p; // 1/8!
        p = asdouble(0x16C16C17u, 0xBF56C16Cu) + t * p; // -1/6!
        p = asdouble(0x55555555u, 0x3FA55555u) + t * p; // 1/4!
        p = asdouble(0x00000000u, 0xBFE00000u) + t * p; // -1/2!
        p = 1.0 + t * p;
        return p;
    }

    // atan for x >= 0: halve twice (atan t = 2 atan(t/(1+sqrt(1+t^2)))),
    // then a Taylor series on the residue in [0, 0.2)
    static double atan_pos(double x)
    {
        if (isnan(x)) return x;
        double u = x;
        int k = 0;
        [loop] while (u > 0.2 && k < 4)
        {
            double u2 = u * u;
            // u^2 is inf past 1.34e154, and RADV's native f64 sqrt turns
            // 1 + inf into garbage there (atan_pos(1e250) collapsed to 0,
            // atan_pos(1e30) survived only because sqrt(inf) came out ~1e30);
            // the exact quotient u/(1+sqrt(1+u^2)) is 1.0 in f64 already, so
            // take it directly (test_log1p_complex, complex128)
            u = isinf(u2) ? 1.0 : u / (1.0 + sqrt(1.0 + u2));
            k++;
        }
        double t = u * u;
        double p = asdouble(0xBDA12F68u, 0xBFA2F684u);  // -1/27
        p = asdouble(0x47AE147Bu, 0x3FA47AE1u) + t * p; // 1/25
        p = asdouble(0x590B2164u, 0xBFA642C8u) + t * p; // -1/23
        p = asdouble(0x18618618u, 0x3FA86186u) + t * p; // 1/21
        p = asdouble(0xBCA1AF28u, 0xBFAAF286u) + t * p; // -1/19
        p = asdouble(0x1E1E1E1Eu, 0x3FAE1E1Eu) + t * p; // 1/17
        p = asdouble(0x11111111u, 0xBFB11111u) + t * p; // -1/15
        p = asdouble(0x13B13B14u, 0x3FB3B13Bu) + t * p; // 1/13
        p = asdouble(0x745D1746u, 0xBFB745D1u) + t * p; // -1/11
        p = asdouble(0x1C71C71Cu, 0x3FBC71C7u) + t * p; // 1/9
        p = asdouble(0x92492492u, 0xBFC24924u) + t * p; // -1/7
        p = asdouble(0x9999999Au, 0x3FC99999u) + t * p; // 1/5
        p = asdouble(0x55555555u, 0xBFD55555u) + t * p; // -1/3
        p = 1.0 + t * p;
        return u * p * pow2(k);
    }

    public static double sin(double x)
    {
        // nan stays nan; +-inf goes to nan (libm semantics). 0.0/0.0 instead
        // of x - x: the compiler folds x - x to 0
        if (isnan(x)) return x;
        if (isinf(x)) return 0.0 / 0.0;
        double ax = abs(x);
        bool neg = x < 0.0;
        if (ax <= asdouble(0x54442D18u, 0x3FE921FBu))  // pi/4
            return neg ? -sin_poly(ax) : sin_poly(ax);
        double r;
        int q = rem_pio2(ax, r);
        double sp = sin_poly(r), cp = cos_poly(r);
        if (q == 0) return neg ? -sp : sp;
        if (q == 1) return neg ? -cp : cp;
        if (q == 2) return neg ? sp : -sp;
        return neg ? cp : -cp;
    }

    public static double cos(double x)
    {
        if (isnan(x)) return x;
        if (isinf(x)) return 0.0 / 0.0;
        if (abs(x) <= asdouble(0x54442D18u, 0x3FE921FBu)) return cos_poly(x);
        double r;
        int q = rem_pio2(abs(x), r);
        double sp = sin_poly(r), cp = cos_poly(r);
        if (q == 0) return cp;
        if (q == 1) return -sp;
        if (q == 2) return -cp;
        return sp;
    }

    public static double tan(double x)
    {
        if (isnan(x)) return x;
        if (isinf(x)) return 0.0 / 0.0;
        bool neg = x < 0.0;
        double ax = abs(x);
        bool cot = false;   // odd quadrant: tan = -cos/sin
        double sp, cp;
        if (ax <= asdouble(0x54442D18u, 0x3FE921FBu)) { sp = sin_poly(ax); cp = cos_poly(ax); }
        else
        {
            double r;
            int q = rem_pio2(ax, r);
            sp = sin_poly(r);
            cp = cos_poly(r);
            if ((q & 1) == 1) cot = true;
        }
        // tan is odd in x; ext_div handles a zero divisor (x = pi/2 rounds to
        // an r of exactly 0 only through the rounding of pi/2, and then the
        // quotient is the huge finite value the CPU also reports)
        double t = cot ? -(cp / sp) : (sp / cp);
        return neg ? -t : t;
    }

    public static double atan(double x)
    {
        if (isnan(x)) return x;
        if (isinf(x)) return x > 0.0 ? asdouble(0x54442D18u, 0x3FF921FBu) : -asdouble(0x54442D18u, 0x3FF921FBu);
        return x < 0.0 ? -atan_pos(-x) : atan_pos(x);
    }

    static bool copysign_isneg(double x)
    {
        uint lo, hi;
        asuint(x, lo, hi);
        return (hi & 0x80000000u) != 0;
    }

    // asin/acos through atan: the (1-x)(1+x) form keeps the cancellation out of
    // 1 - x^2, and atan's large-argument branch is exact there
    public static double asin(double x)
    {
        if (isnan(x)) return x;
        if (abs(x) > 1.0) return 0.0 / 0.0;
        bool neg = x < 0.0;
        double ax = abs(x);
        if (ax == 1.0) return neg ? -asdouble(0x54442D18u, 0x3FF921FBu) : asdouble(0x54442D18u, 0x3FF921FBu);
        if (ax == 0.0) return x;
        double d = sqrt((1.0 - ax) * (1.0 + ax));
        double res = atan_pos(ax / d);
        return neg ? -res : res;
    }

    public static double acos(double x)
    {
        if (isnan(x)) return x;
        if (abs(x) > 1.0) return 0.0 / 0.0;
        if (x == 1.0) return 0.0;
        if (x == -1.0) return asdouble(0x54442D18u, 0x400921FBu);
        double d = sqrt((1.0 - x) * (1.0 + x));  // >= 0, 0 only at +-1
        return atan2_core(d, x);
    }

    public static double atan2(double y, double x) { return atan2_core(y, x); }

    // IEEE-correctly-rounded sqrt. RADV's native f64 sqrt flushes subnormal
    // inputs to zero and lands millions of ulps off for inputs like
    // (1 + 2^-52) * 2^-1022, so the value is decomposed by bits into
    // x = t * 2^(2k) with t in [1, 4), sqrt(t) is seeded from the native op
    // and refined with two Newton steps (f64 multiply is bit-exact on this
    // driver, f64 division within 1 ulp), and the final ulp is settled with
    // exact arithmetic: two_product splits c*c into an exact p + e pair, the
    // exact comparison e vs t - p decides which side of t c*c falls on, and
    // the grid point closer to sqrt(t) is picked by comparing t with the
    // midpoint square. Every intermediate is a normal f64, so the driver's
    // subnormal flushing can never touch them.
    public static double sqrt_exact(double x)
    {
        uint lo, hi;
        asuint(x, lo, hi);
        uint E = (hi >> 20) & 0x7FF;
        uint frac_hi = hi & 0xFFFFFu;
        uint frac_lo = lo;
        int e2;
        if (E != 0)
        {
            e2 = int(E) - 1023;
        }
        else
        {
            // subnormal: x = m * 2^-1074, m the 52-bit mantissa. With j the
            // MSB position of m: x = (m / 2^j) * 2^(j - 1074); re-encode
            // m / 2^j in [1, 2) as the mantissa of a normal
            uint64_t m = (uint64_t(frac_hi) << 32) | frac_lo;
            int j = 0;
            uint64_t msk = m;
            [loop] while (msk > 1u) { msk >>= 1; j++; }
            e2 = j - 1074;
            uint64_t f = (m - (uint64_t(1) << j)) << (52 - j);
            frac_hi = uint32_t(f >> 32);
            frac_lo = uint32_t(f);
        }
        // t = 1.f * 2^(0 or 1) in [1, 4), sqrt(x) = sqrt(t) * 2^k with 2k = e2
        // or e2 - 1 (k as low as -537 keeps 2^k a normal f64)
        bool odd = (e2 & 1) != 0;
        double t = asdouble(frac_lo, ((odd ? 1024u : 1023u) << 20) | frac_hi);
        int k = odd ? (e2 - 1) / 2 : e2 / 2;
        double r = sqrt(t);
        r = 0.5 * (r + t / r);
        r = 0.5 * (r + t / r);
        // walk r onto the grid bracket of sqrt(t): at most a couple of steps
        // from the seed, which is within ~1 ulp already
        double g_lo = 0.0;
        double g_hi = 0.0;
        bool have_bracket = false;
        [loop] for (int it = 0; it < 4; it++)
        {
            int s = cmp_square(r, t);
            if (s == 0) { have_bracket = false; break; }   // r is sqrt(t) itself
            double nb = (s < 0) ? next_up(r) : next_down(r);
            int s2 = cmp_square(nb, t);
            if (s2 == 0) { r = nb; have_bracket = false; break; }
            if (s2 != s)                                    // t strictly between
            {
                g_lo = (s < 0) ? r : nb;                    // square below t
                g_hi = (s < 0) ? nb : r;
                have_bracket = true;
                break;
            }
            r = nb;                                         // same side: keep walking
        }
        if (have_bracket)
        {
            // s in (g_lo, g_hi) strictly: the round-to-nearest winner is the
            // grid point on s's side of the midpoint m = g_lo + ulp/2, i.e.
            // t's side of m*m = g_lo^2 + g_lo*ulp + ulp^2/4. Every piece is
            // an exact f64 (Sterbenz for t - p, Dekker for g_lo^2, exact
            // power-of-two products for the ulp terms), so the sign of their
            // difference folds through TwoSum pairs; the only rounding left
            // is in folding the residuals, which sits at the ~2^-106
            // relative level - a mispick needs sqrt(t) that close to the
            // midpoint of a grid interval
            uint2 gb;
            asuint(g_lo, gb.x, gb.y);
            double ulp = asdouble(0u, uint32_t(int((gb.y >> 20) & 0x7FF) - 52) << 20);
            double p, e;
            two_product(g_lo, g_lo, p, e);
            double P1 = g_lo * ulp;                  // exact
            double P2 = 0.25 * (ulp * ulp);          // exact
            double hi = t - p;                       // exact (Sterbenz)
            double lo = 0.0;
            double s, rr, lo2, lo3;
            two_sum(hi, -e, s, rr);   hi = s; two_sum(lo, rr, lo2, lo3); lo = lo2;
            two_sum(hi, -P1, s, rr);  hi = s; two_sum(lo, rr, lo2, lo3); lo = lo2;
            two_sum(hi, -P2, s, rr);  hi = s; two_sum(lo, rr, lo2, lo3); lo = lo2;
            two_sum(hi, lo, s, rr);                  // total = s + rr, exactly
            int side = (s != 0.0) ? ((s > 0.0) ? 1 : -1)
                                  : ((rr > 0.0) ? 1 : ((rr < 0.0) ? -1 : 0));
            // side > 0: t above the midpoint square, sqrt(t) above m -> g_hi
            if (side > 0) r = g_hi;
            else if (side < 0) r = g_lo;
            else r = ((gb.x & 1u) == 0) ? g_lo : g_hi;   // exact tie: even mantissa
        }
        return r * asdouble(0u, uint32_t(k + 1023) << 20);
    }

    // +1 ulp / -1 ulp on a positive double: the 32-bit low word wraps at the
    // binade boundary, so the carry/borrow moves into the high word
    static double next_up(double v)
    {
        uint2 b;
        asuint(v, b.x, b.y);
        uint nl = b.x + 1u;
        return asdouble(nl, b.y + ((nl == 0u) ? 1u : 0u));
    }
    static double next_down(double v)
    {
        uint2 b;
        asuint(v, b.x, b.y);
        return asdouble(b.x - 1u, b.y - ((b.x == 0u) ? 1u : 0u));
    }

    // exact a*b as p + e with p = RN(a*b): the driver's f64 multiply is
    // correctly rounded and the 27-bit Veltkamp split needs no FMA; every
    // product below is exact, so e represents a*b - p exactly
    static void two_product(double a, double b, out double p, out double e)
    {
        double ca = asdouble(0x00000001u, 0x41A00000u);      // 2^27 + 1
        double ta = ca * a;
        double ahi = ta - (ta - a);
        double alo = a - ahi;
        double tb = ca * b;
        double bhi = tb - (tb - b);
        double blo = b - bhi;
        p = a * b;
        e = ((ahi * bhi - p) + ahi * blo + alo * bhi) + alo * blo;
    }

    // the sign of c*c - t, exactly: c*c = p + e, t - p is exact (Sterbenz,
    // both within a factor of 2), so e vs (t - p) compares the exact values
    static int cmp_square(double c, double t)
    {
        double p, e;
        two_product(c, c, p, e);
        double d = t - p;
        if (e < d) return -1;
        if (e > d) return 1;
        return 0;
    }

    // exact a + b as s + err (Knuth's TwoSum; the driver's f64 add is
    // correctly rounded, which is all this needs)
    static void two_sum(double a, double b, out double s, out double err)
    {
        s = a + b;
        double bb = s - a;
        err = (a - (s - bb)) + (b - bb);
    }

    static double atan2_core(double y, double x)
    {
        if (isnan(x) || isnan(y)) return x + y;
        if (y == 0.0)
        {
            if (copysign_isneg(x)) return copysign_isneg(y) ? -asdouble(0x54442D18u, 0x400921FBu) : asdouble(0x54442D18u, 0x400921FBu);
            return y;
        }
        if (x == 0.0) return copysign_isneg(y) ? -asdouble(0x54442D18u, 0x3FF921FBu) : asdouble(0x54442D18u, 0x3FF921FBu);
        if (isinf(x))
        {
            // atan2(+-inf, +-inf): +-3pi/4 past -inf, +-pi/4 past +inf - the
            // sign of x picks the quadrant (complex log/angle land here with
            // x = re(z), y = im(z)); the old code returned +-3pi/4 for both
            // and with a lo word that is not 3pi/4 at all (atan(inf, inf)
            // came out 2.3561936 instead of pi/4 = 0.7853982)
            if (isinf(y))
            {
                if (copysign_isneg(x))
                    return copysign_isneg(y) ? -asdouble(0x7F3321D2u, 0x4002D97Cu) : asdouble(0x7F3321D2u, 0x4002D97Cu);
                return copysign_isneg(y) ? -asdouble(0x54442D18u, 0x3FE921FBu) : asdouble(0x54442D18u, 0x3FE921FBu);
            }
            if (copysign_isneg(x)) return copysign_isneg(y) ? -asdouble(0x54442D18u, 0x400921FBu) : asdouble(0x54442D18u, 0x400921FBu);
            return copysign_isneg(y) ? -0.0 : 0.0;
        }
        if (isinf(y)) return copysign_isneg(y) ? -asdouble(0x54442D18u, 0x3FF921FBu) : asdouble(0x54442D18u, 0x3FF921FBu);
        double m = atan_pos(abs(y) / abs(x));
        if (!copysign_isneg(x)) return copysign_isneg(y) ? -m : m;
        double res = asdouble(0x54442D18u, 0x400921FBu) - m;
        return copysign_isneg(y) ? -res : res;
    }
}

public extension<T : __BuiltinFloatingPointType> T : IDtypeOps
{
    // half routes through float32 like the CPU's opmath (the CPU computes half
    // pow in fp32 too); float64 must not - the fp32 route is ~5e-7 off, which
    // the fp64 reference tolerances reject - so the 8-byte case calls the
    // exact implementation. __realCast is the only generic T <-> double
    // conversion slang accepts (the builtin constructors are ambiguous).
    public static T ext_pow_exact(T a, T b)
    {
        if (sizeof(T) == 8)
            return __realCast<T>(VulkanDoubleMath.pow(__realCast<double>(a), __realCast<double>(b)));
        // f32 (and, through it, half/bfloat16 opmath): the native pow is
        // ~2e-6 off in relative terms, the fp64 path lands within 1 ulp; the
        // conversions and the narrowing are bit-exact, so f32-subnormal
        // results survive too
        return T(float(f64_to_f32_exact(VulkanDoubleMath.pow(f32_to_f64_exact(a.toFloat()), f32_to_f64_exact(b.toFloat())))));
    }

    public static T ext_pow(T a, T b)
    {
        // RADV flushes subnormals in value comparisons, so the zero and sign
        // dispatch reads the bits for the 4-byte types: a subnormal base is
        // NOT zero (pow(1e-40, 0.5) = 1e-20, not 0), and a subnormal exponent
        // is not +-0 (a^b rounds to 1 like a^0 for every finite a, which the
        // exact path below produces anyway)
        uint ua = sizeof(T) < 8 ? asuint(a.toFloat()) : 0u;
        uint ub = sizeof(T) < 8 ? asuint(b.toFloat()) : 0u;
        // the f64 sign bit comes from the high word: a value comparison can't
        // separate -0 from +0 (a > 0 is false for both), which flipped
        // pow(+0, -1) to -inf (numpy and the CPU give +inf)
        uint f64_hi = 0u;
        if (sizeof(T) == 8)
        {
            uint f64_lo;
            asuint(__realCast<double>(a), f64_lo, f64_hi);
        }
        bool b_zero = sizeof(T) < 8 ? (ub & 0x7FFFFFFFu) == 0 : b == T(0.0);
        bool b_nan = isnan(b);
        bool a_zero = sizeof(T) < 8 ? (ua & 0x7FFFFFFFu) == 0 : a == T(0.0);
        bool a_pos = sizeof(T) < 8 ? (ua & 0x80000000u) == 0 : (f64_hi & 0x80000000u) == 0;
        if (b_zero) return T(1.0);
        else if (sizeof(T) < 8 ? ub == 0x3F800000u : b == T(1.0)) return a;
        else if (sizeof(T) < 8 ? ub == 0x40000000u : b == T(2.0)) return a * a;
        else if (sizeof(T) < 8 ? ua == 0x3F800000u : a == T(1.0)) return T(1.0);
        else if (b_nan) return T(0.0) / T(0.0);
        else if (a_zero)
        {
            // C99 (== std::pow == np.power): (-0)^y is -inf for a negative odd
            // integer y and -0 for a positive one; every other 0^y keeps
            // +inf/+0. The old branch returned +inf/+0 always, which flipped
            // the sign of pow(-0, -1) (test_reference_numerics_small_values,
            // pow and float_power in every float dtype)
            bool odd = frac(b) == T(0.0) && frac(b * T(0.5)) != T(0.0);
            if (sizeof(T) < 8 ? (ub & 0x80000000u) != 0 : b < T(0.0))
                return (!a_pos && odd) ? -T(1.0) / T(0.0) : T(1.0) / T(0.0);
            return (!a_pos && odd) ? -T(0.0) : T(0.0);
        }
        else if (a_pos) { return ext_pow_exact(a, b); }
        else if (isinf(b)) { return ext_pow_exact(abs(a), b); }
        else if (frac(b) != T(0.0)) { return T(0.0) / T(0.0); /* NaN */ }

        T res = ext_pow_exact(abs(a), b);
        if (frac(abs(b) * T(0.5)) != T(0.0)) { return -res; }  // b is an odd integer
        return res;
    }

    // max/min propagate NaN (a + b is NaN if either is), fmax/fmin suppress it
    // ties return a (self): clamp_min(-0, 0) and relu keep the self's signed
    // zero, and torch.maximum agrees with the CPU on -0 vs +0; NaNs still win
    // (a + b is NaN) either way
    public static T ext_max(T a, T b) { if (isnan(a) || isnan(b)) return a + b; return (a >= b) ? a : b; }
    public static T ext_min(T a, T b) { if (isnan(a) || isnan(b)) return a + b; return (a <= b) ? a : b; }
    public static T ext_zero() { return T(0); }
    public static T ext_one() { return T(1); }

    public static T ext_lowest() { T zero = T(0); return T(-1.0) / zero; }
    public static T ext_highest() { T zero = T(0); return T(1.0) / zero; }

    // IEEE negation is a sign-bit flip, including on NaN - but RADV's
    // OpFNegate canonicalizes a NaN's sign to positive, so the flip goes
    // through the bit pattern instead
    public static T ext_neg(T a)
    {
        if (sizeof(T) == 8)
        {
            // the f64 sign bit is bit 63: the top bit of the HIGH word (RADV's
            // plain negation loses the sign of NaNs, hence the bit flip)
            double d = __realCast<double>(a);
            uint lo, hi;
            asuint(d, lo, hi);
            return __realCast<T>(asdouble(lo, hi ^ 0x80000000u));
        }
        if (sizeof(T) == 4) return T(asfloat(asuint(a.toFloat()) ^ 0x80000000u));
        // half: flip at fp32, rounding a sign-flipped value is exact
        return T(asfloat(asuint(a.toFloat()) ^ 0x80000000u));
    }
    public static T ext_threshold_backward(T grad, T self, T threshold) { return (self > threshold) ? grad : T(0); }
    public static T ext_add(T a, T b) { return a + b; }
    public static T ext_sub(T a, T b) { return a - b; }
    public static T ext_mul(T a, T b) { return a * b; }
    public static T ext_div(T a, T b)
    {
        if (sizeof(T) == 4)
        {
            // RADV lowers OpFDiv through a reciprocal that flushes subnormals
            // to zero: 1.3e38 / 3.3e38 -> 0 instead of 0.4002, 1e-40 / 2 -> 0.
            // Quotients or reciprocals that could be subnormal go through
            // fp64, where the same division never leaves the normal range;
            // the conversions are bit-exact on both sides, so an fp32 tie is
            // exactly representable in fp64 and rounds like the CPU does.
            float fa = a.toFloat(), fb = b.toFloat();
            uint ua = asuint(fa), ub = asuint(fb);
            int ea = int((ua >> 23) & 0xFF), eb = int((ub >> 23) & 0xFF);
            bool subnormal_in = (ea == 0 && (ua & 0x7FFFFF) != 0) || (eb == 0 && (ub & 0x7FFFFF) != 0);
            if (subnormal_in || eb >= 121 || (ea - eb) < -121)
            {
                double qa = f32_to_f64_exact(fa), qb = f32_to_f64_exact(fb);
                return T(float(f64_to_f32_exact(f64_divide_safe(qa, qb))));
            }
        }
        if (sizeof(T) == 8) return __realCast<T>(f64_divide_safe(__realCast<double>(a), __realCast<double>(b)));
        return a / b;
    }

    public static T ext_floor(T a) { return floor(a); }
    public static T ext_ceil(T a) { return ceil(a); }
    public static T ext_trunc(T a) { return trunc(a); }

    public static T ext_round(T a)
    {
        T r = floor(a);
        T d = a - r;
        if (d < T(0.5)) return r;
        if (d > T(0.5)) return r + T(1);
        return (frac(r * T(0.5)) == T(0)) ? r : r + T(1);  // round half to even
    }

    public static T ext_frac(T a) { return a - trunc(a); }
    // slang's abs lowers to GLSL FSign, whose ACO lowering flushes f32
    // subnormals on RADV (abs(1e-38f) -> 0). Clearing the sign bit instead is
    // exact for zero, NaN and subnormals on every floating type.
    public static T ext_abs(T a)
    {
        if (sizeof(T) < 4) return T(float.ext_abs(a.toFloat()));
        if (sizeof(T) == 8)
        {
            uint lo, hi;
            asuint(__realCast<double>(a), lo, hi);
            return __realCast<T>(asdouble(lo, hi & 0x7FFFFFFFu));
        }
        return T(asfloat(asuint(a.toFloat()) & 0x7FFFFFFFu));
    }

    // the sign of a f32 subnormal can't come from value comparisons (RADV
    // flushes the operands), so zero is tested on the bits and the magnitude
    // is replaced with +-1 by writing the exponent field
    public static T ext_sign(T a)
    {
        if (isnan(a)) return a;
        if (sizeof(T) < 4) return T(float.ext_sign(a.toFloat()));
        if (sizeof(T) == 8)
        {
            uint lo, hi;
            asuint(__realCast<double>(a), lo, hi);
            if (lo == 0u && (hi & 0x7FFFFFFFu) == 0) return a;
            return __realCast<T>(asdouble(0u, (hi & 0x80000000u) | 0x7FF00000u));
        }
        uint u = asuint(a.toFloat());
        if ((u & 0x7FFFFFFFu) == 0) return a;
        return T(asfloat((u & 0x80000000u) | 0x3F800000u));
    }

    public static T ext_fmax(T a, T b) { if (isnan(a)) return b; if (isnan(b)) return a; return max(a, b); }
    public static T ext_fmin(T a, T b) { if (isnan(a)) return b; if (isnan(b)) return a; return min(a, b); }
    // exact at any quotient size: t is the largest b * 2^k <= |a|, then |a| keeps t <= x < 2t,
    // so every subtraction is exact (Sterbenz). a - b * trunc(a / b) rounds once the quotient is large
    public static T ext_fmod(T a, T b)
    {
        if (sizeof(T) < 4) return T(float.ext_fmod(a.toFloat(), b.toFloat()));
        if (isnan(a) || isnan(b) || isinf(a) || b == T(0)) return T(0.0) / T(0.0);  // NaN

        T x = abs(a);
        T y = abs(b);
        if (isinf(y) || x < y) return a;

        T t = y;
        [loop] while (t * T(2) <= x) t = t * T(2);
        [loop] while (t >= y)
        {
            if (x >= t) x = x - t;
            t = t * T(0.5);
        }
        return (a < T(0)) ? -x : x;
    }

    // as torch computes it: fmod, then moved into the divisor's sign
    public static T ext_remainder(T a, T b)
    {
        T r = ext_fmod(a, b);
        if (r != T(0) && ((r < T(0)) != (b < T(0)))) r = r + b;
        return r;
    }

    // as torch computes it: the quotient of a - fmod(a, b) rounded to the nearest whole number,
    // with a zero quotient keeping the sign of a / b
    public static T ext_floor_divide(T a, T b)
    {
        if (sizeof(T) < 4) return T(float.ext_floor_divide(a.toFloat(), b.toFloat()));
        if (b == T(0)) return a / b;

        T mod = ext_fmod(a, b);
        // through ext_div: RADV's reciprocal flushes a subnormal 1/b to zero, and
        // with a huge divisor (2.5e38) (a - mod) / b collapses to -0, turning
        // floor(-1.29) = -2 into -0/-1 (test_div_rounding_numpy, float32+float64)
        T div = ext_div(a - mod, b);
        if (mod != T(0) && ((b < T(0)) != (mod < T(0)))) div = div - T(1);

        if (div != T(0))
        {
            T floordiv = floor(div);
            if (div - floordiv > T(0.5)) floordiv = floordiv + T(1);
            return floordiv;
        }
        T q = ext_div(a, b);
        bool negative = q < T(0) || (q == T(0) && ext_div(T(1), q) < T(0));
        return negative ? -T(0) : T(0);
    }

    public static bool ext_eq(T a, T b) { return a == b; }
    public static bool ext_ne(T a, T b) { return a != b; }
    public static bool ext_lt(T a, T b) { return a < b; }
    public static bool ext_le(T a, T b) { return a <= b; }
    public static bool ext_gt(T a, T b) { return a > b; }
    public static bool ext_ge(T a, T b) { return a >= b; }
    public static bool ext_nonzero(T a) { return a != T(0); }
    public static bool ext_isnan(T a) { return isnan(a); }

    public static T ext_atan2(T a, T b)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.atan2(__realCast<double>(a), __realCast<double>(b)));
        return T(float(f64_to_f32_exact(VulkanDoubleMath.atan2(f32_to_f64_exact(a.toFloat()), f32_to_f64_exact(b.toFloat())))));
    }

    public static T ext_exp(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.exp(__realCast<double>(a)));
        // |a| <= 20 stays on the native f32 op (the hot path: softmax, sigmoid);
        // beyond that the f32 argument rounding of a*log2(e) costs up to ~15
        // ulps, while the f64 path is exact to the last f32 bit
        if (sizeof(T) == 4 && (a > T(20.0) || a < T(-20.0)))
            return T(float(f64_to_f32_exact(VulkanDoubleMath.exp(f32_to_f64_exact(a.toFloat())))));
        return exp(a);
    }

    public static T ext_log(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.log(__realCast<double>(a)));
        // RADV flushes f32 subnormals in value comparisons (a == 0 fires for
        // 1e-40), so the dispatch reads the exponent field off the bits:
        // exp == 0 covers zero and the subnormals, which the native path
        // would log as -inf; subnormals go through the exact f64 compute
        float av = a.toFloat();
        uint u = asuint(av);
        if ((u & 0x7F800000u) == 0x7F800000u) return T(log(av));  // +-inf and NaN: the native path is exact
        if ((u & 0x7F800000u) == 0)
        {
            if ((u & 0x007FFFFFu) == 0) return T(-1.0) / T(0.0);  // +-0: -inf
            return T(float(f64_to_f32_exact(VulkanDoubleMath.log(f32_to_f64_exact(av)))));
        }
        if ((u & 0x80000000u) != 0) return T(0.0) / T(0.0);   // negative finite: NaN
        return T(log(av));
    }

    // IEEE sqrt of a negative is NaN; a bare native sqrt is undefined on
    // SPIR-V and at least one f64 path returns +inf instead. The sign test
    // reads the bits: RADV flushes subnormals in value comparisons, so
    // sqrt(-1e-40) would take sqrt(-0) = -0 instead of NaN. -0 stays -0
    public static T ext_sqrt(T a)
    {
        if (sizeof(T) == 8)
        {
            double d = __realCast<double>(a);
            uint lo, hi;
            asuint(d, lo, hi);
            if ((hi & 0x80000000u) != 0 && ((hi & 0x7FFFFFFFu) != 0 || lo != 0))
                return T(0.0) / T(0.0);
            // +-inf, NaN and +-0 are exact as-is; everything finite and
            // nonzero goes through sqrt_exact (the native f64 sqrt flushes
            // subnormal inputs to zero and misrounds elsewhere). The zero
            // test needs lo == 0 as well: every subnormal has hi == 0 too
            if ((hi & 0x7FF00000u) == 0x7FF00000u || (lo == 0 && (hi & 0x7FFFFFFFu) == 0))
                return a;
            return __realCast<T>(VulkanDoubleMath.sqrt_exact(d));
        }
        uint u = asuint(a.toFloat());
        if ((u & 0x80000000u) != 0 && (u & 0x7FFFFFFFu) != 0)
            return T(0.0) / T(0.0);                       // negative nonzero: NaN
        if ((u & 0x7F800000u) == 0 && (u & 0x007FFFFFu) != 0)
        {
            // f32 subnormal: the native sqrt flushes the input to 0. Square
            // roots of subnormals are normal f32 values, exact from the
            // widened f64 sqrt: the conversions here are bit-exact and the
            // true result is never at a double-rounding boundary (verified
            // over all 2^23 subnormals), so the f64-then-narrow result is
            // the correctly rounded f32
            return T(float(f64_to_f32_exact(VulkanDoubleMath.sqrt_exact(f32_to_f64_exact(asfloat(u))))));
        }
        return sqrt(a);
    }
    public static T ext_reciprocal(T a) { return ext_div(T(1.0), a); }
    // f32 routes through the f64 path as well: the native sin/cos/tan lose
    // argument reduction past ~1e4, and the f64 path rounds to within 1 ulp of
    // the CPU result everywhere
    public static T ext_sin(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.sin(__realCast<double>(a)));
        return T(float(f64_to_f32_exact(VulkanDoubleMath.sin(f32_to_f64_exact(a.toFloat())))));
    }
    public static T ext_cos(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.cos(__realCast<double>(a)));
        return T(float(f64_to_f32_exact(VulkanDoubleMath.cos(f32_to_f64_exact(a.toFloat())))));
    }
    public static T ext_tan(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.tan(__realCast<double>(a)));
        return T(float(f64_to_f32_exact(VulkanDoubleMath.tan(f32_to_f64_exact(a.toFloat())))));
    }
    public static T ext_asin(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.asin(__realCast<double>(a)));
        return T(float(f64_to_f32_exact(VulkanDoubleMath.asin(f32_to_f64_exact(a.toFloat())))));
    }
    public static T ext_acos(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.acos(__realCast<double>(a)));
        return T(float(f64_to_f32_exact(VulkanDoubleMath.acos(f32_to_f64_exact(a.toFloat())))));
    }
    public static T ext_atan(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.atan(__realCast<double>(a)));
        return T(float(f64_to_f32_exact(VulkanDoubleMath.atan(f32_to_f64_exact(a.toFloat())))));
    }
    public static T ext_sinh(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.sinh(__realCast<double>(a)));
        // slang's builtin sinh(x) = (exp(x) - exp(-x)) / 2 is 1 ulp off in each
        // exp, and the small-argument difference is dominated by that (1.7e-5
        // relative at x = 0.001, 4e-6 at x = pi/1000 - the sinc and complex-sin
        // tolerances reject it). The Taylor form is under 1 ulp through 0.5;
        // past that slang's native exp misrounds large arguments by up to
        // ~1e-5 relative (sinh/cosh(26) came out ~170 ulps off, which the
        // complex64 sinc extremal test rejects), so |x| >= 0.5 goes through
        // the exact f64 path like ext_sin/ext_cos.
        T x = a;
        T x2 = x * x;
        if (abs(x) < T(0.5))
            return x + x * x2 * (T(0.16666666666666666) + x2 * (T(0.008333333333333333) + x2 * T(0.0001984126984126984)));
        return T(float(f64_to_f32_exact(VulkanDoubleMath.sinh(f32_to_f64_exact(a.toFloat())))));
    }
    public static T ext_cosh(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.cosh(__realCast<double>(a)));
        // slang's builtin cosh(x) = (exp(x) + exp(-x)) / 2 inherits the same
        // large-argument exp misrounding as sinh (cosh(26) ~170 ulps off, the
        // complex64 sinc/sin tests reject it); the exact f64 path is sub-ulp
        return T(float(f64_to_f32_exact(VulkanDoubleMath.cosh(f32_to_f64_exact(a.toFloat())))));
    }
    public static T ext_tanh(T a) { if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.tanh(__realCast<double>(a))); return tanh(a); }
    public static T ext_exp2(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.exp2(__realCast<double>(a)));
        return exp2(a);
    }

    public static T ext_log2(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.log2(__realCast<double>(a)));
        // bit-based dispatch, see ext_log: RADV's value comparisons flush
        // f32 subnormals to zero, which would return -inf for 1e-40
        float av = a.toFloat();
        uint u = asuint(av);
        if ((u & 0x7F800000u) == 0x7F800000u) return T(log2(av));  // +-inf and NaN: the native path is exact
        if ((u & 0x7F800000u) == 0)
        {
            if ((u & 0x007FFFFFu) == 0) return T(-1.0) / T(0.0);  // +-0: -inf
            return T(float(f64_to_f32_exact(VulkanDoubleMath.log2(f32_to_f64_exact(av)))));
        }
        if ((u & 0x80000000u) != 0) return T(0.0) / T(0.0);   // negative finite: NaN
        return T(log2(av));
    }

    public static T ext_log10(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.log10(__realCast<double>(a)));
        // bit-based dispatch, see ext_log
        float av = a.toFloat();
        uint u = asuint(av);
        if ((u & 0x7F800000u) == 0x7F800000u) return T(log10(av));  // +-inf and NaN: the native path is exact
        if ((u & 0x7F800000u) == 0)
        {
            if ((u & 0x007FFFFFu) == 0) return T(-1.0) / T(0.0);  // +-0: -inf
            return T(float(f64_to_f32_exact(VulkanDoubleMath.log10(f32_to_f64_exact(av)))));
        }
        if ((u & 0x80000000u) != 0) return T(0.0) / T(0.0);   // negative finite: NaN
        return T(log10(av));
    }

    // a Taylor series near zero, where exp(a) - 1 cancels to nothing
    public static T ext_expm1(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.expm1(__realCast<double>(a)));
        if (sizeof(T) < 4) return T(float.ext_expm1(a.toFloat()));
        // a subnormal input flushes to zero inside the f32 series (and the
        // driver flushes the subnormal result of a*p as well); the CPU keeps
        // expm1(subnormal) = subnormal, so lift those to the f64 path
        if (abs(a) < T(1.1754943508222875e-38))
            return T(float(f64_to_f32_exact(VulkanDoubleMath.expm1(f32_to_f64_exact(a.toFloat())))));
        if (abs(a) >= T(0.5)) return ext_exp(a) - T(1);
        T p = T(1.0 / 362880.0);
        p = T(1.0 / 40320.0) + a * p;
        p = T(1.0 / 5040.0) + a * p;
        p = T(1.0 / 720.0) + a * p;
        p = T(1.0 / 120.0) + a * p;
        p = T(1.0 / 24.0) + a * p;
        p = T(1.0 / 6.0) + a * p;
        p = T(0.5) + a * p;
        p = T(1) + a * p;
        return a * p;
    }

    // log1p(a) = 2 atanh(s) with s = a / (2 + a), a short odd series near zero, where log(1 + a) loses a
    public static T ext_log1p(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.log1p(__realCast<double>(a)));
        if (sizeof(T) < 4) return T(float.ext_log1p(a.toFloat()));
        // subnormal input: the s = a / (2 + a) decomposition flushes, and
        // log1p(a) = a to f32 precision anyway — keep it exact via f64
        if (abs(a) < T(1.1754943508222875e-38))
            return T(float(f64_to_f32_exact(VulkanDoubleMath.log1p(f32_to_f64_exact(a.toFloat())))));
        if (a < T(-0.25) || a > T(0.4)) return ext_log(T(1) + a);
        T s = a / (T(2) + a);
        T s2 = s * s;
        T p = T(1.0 / 15.0);
        p = T(1.0 / 13.0) + s2 * p;
        p = T(1.0 / 11.0) + s2 * p;
        p = T(1.0 / 9.0) + s2 * p;
        p = T(1.0 / 7.0) + s2 * p;
        p = T(1.0 / 5.0) + s2 * p;
        p = T(1.0 / 3.0) + s2 * p;
        p = T(1) + s2 * p;
        return T(2) * s * p;
    }
    // 1/sqrt: through ext_div so a NaN under the radical (negative or -inf
    // input) propagates - the raw division loses it (1/NaN -> 0 on this driver)
    public static T ext_rsqrt(T a) { return ext_div(T(1.0), ext_sqrt(a)); }
    public static T ext_sigmoid(T a) { return T(1) / (T(1) + ext_exp(-a)); }
    // Metal's half asinh is several ulps off (up to ~0.03 relative in the
    // OpInfo ranges), so sub-fp32 inputs are lifted to fp32 like on CPU
    public static T ext_asinh(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.asinh(__realCast<double>(a)));
        if (sizeof(T) < 4) return T(float.ext_asinh(a.toFloat()));
        // slang's builtin asinh squares x in fp32: asinh(1e20) is inf there
        // while the CPU keeps 46.7 (test_reference_numerics_large, asinh);
        // the f64 form is guarded at 2^512 and exact here
        return T(float(VulkanDoubleMath.asinh(f32_to_f64_exact(a.toFloat()))));
    }
    public static T ext_acosh(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.acosh(__realCast<double>(a)));
        // the builtin acosh has the same fp32 overflow at x = 1e20
        return T(float(VulkanDoubleMath.acosh(f32_to_f64_exact(a.toFloat()))));
    }
    public static T ext_atanh(T a)
    {
        if (sizeof(T) == 8) return __realCast<T>(VulkanDoubleMath.atanh(__realCast<double>(a)));
        return atanh(a);
    }
    // multiplied out: radians()/degrees() have no 64-bit form in SPIR-V
    public static T ext_deg2rad(T a) { return a * T(0.017453292519943295); }
    public static T ext_rad2deg(T a) { return a * T(57.29577951308232); }

    // the exponent of erfc(z) = t * exp(-z^2 + P(t)), t = 1 / (1 + z / 2), for z >= 0: Numerical Recipes'
    // erfcc Chebyshev fit, with fractional error under 1.2e-7 everywhere
    static float _erfc_poly(float t)
    {
        return -1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f +
            t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
    }

    // erfc(z) for z >= 0
    static float _erfc_pos(float z)
    {
        float t = 1.0f / (1.0f + 0.5f * z);
        return t * exp(-z * z + _erfc_poly(t));
    }

    // erf: its Maclaurin series below 0.5, where 1 - erfc would cancel, and 1 - erfc above
    public static T ext_erf(T a)
    {
        float x = a.toFloat();
        float ax = abs(x);
        if (ax < 0.5f)
        {
            float x2 = x * x;
            float p = -1.0f / 1320.0f;
            p = 1.0f / 216.0f + x2 * p;
            p = -1.0f / 42.0f + x2 * p;
            p = 1.0f / 10.0f + x2 * p;
            p = -1.0f / 3.0f + x2 * p;
            p = 1.0f + x2 * p;
            return T(1.1283791670955126f * x * p);  // 2 / sqrt(pi)
        }
        float y = 1.0f - _erfc_pos(ax);
        return T(x < 0.0f ? -y : y);
    }

    public static T ext_erfc(T a)
    {
        float x = a.toFloat();
        float e = _erfc_pos(abs(x));
        return T(x >= 0.0f ? e : 2.0f - e);
    }

    // erfcx(x) = exp(x^2) erfc(x): for x >= 0 the exp(-x^2) inside erfc cancels, so it never overflows
    public static T ext_erfcx(T a)
    {
        float x = a.toFloat();
        float z = abs(x);
        float t = 1.0f / (1.0f + 0.5f * z);
        float e = t * exp(_erfc_poly(t));
        return T(x >= 0.0f ? e : 2.0f * exp(x * x) - e);
    }

    // log(ndtr(x)), ndtr(x) = erfc(-x / sqrt 2) / 2: in log space for x < 0, so the far left tail stays finite
    public static T ext_log_ndtr(T a)
    {
        float x = a.toFloat();
        float w = -x * 0.7071067811865476f;
        if (w >= 0.0f)
        {
            float t = 1.0f / (1.0f + 0.5f * w);
            return T(-0.6931471805599453f + log(t) - w * w + _erfc_poly(t));  // log(1/2) + log(erfc(w))
        }
        return T(float.ext_log1p(-0.5f * _erfc_pos(-w)));
    }

    // erfinv: Giles (2010) two-branch polynomial approximation (branch split at w = 5)
    public static T ext_erfinv(T a)
    {
        float x = a.toFloat();
        if (x >= 1.0f || x <= -1.0f)
        {
            float zero = 0.0f;
            if (x == 1.0f) return T(1.0f / zero);
            if (x == -1.0f) return T(-1.0f / zero);
            return T(0.0f / zero);
        }

        float w = -log((1.0f - x) * (1.0f + x));
        float p;
        if (w < 5.0f)
        {
            w -= 2.5f;
            p = 2.81022636e-08f;
            p = 3.43273939e-07f + p * w;
            p = -3.5233877e-06f + p * w;
            p = -4.39150654e-06f + p * w;
            p = 0.00021858087f + p * w;
            p = -0.00125372503f + p * w;
            p = -0.00417768164f + p * w;
            p = 0.246640727f + p * w;
            p = 1.50140941f + p * w;
        }
        else
        {
            w = sqrt(w) - 3.0f;
            p = -0.000200214257f;
            p = 0.000100950558f + p * w;
            p = 0.00134934322f + p * w;
            p = -0.00367342844f + p * w;
            p = 0.00573950773f + p * w;
            p = -0.0076224613f + p * w;
            p = 0.00943887047f + p * w;
            p = 1.00167406f + p * w;
            p = 2.83297682f + p * w;
        }
        return T(p * x);
    }

    public static T ext_sinc(T a)
    {
        // The unqualified sin is std450's fast float approximation (RADV put
        // sinc(-0.001) at 1.0000453, 4.7e-5 off) and the raw division flushed
        // the subnormal pi*x (sinc(-1e-30) came out 1.19e23). pi*x keeps the
        // CPU's float constant for fp32 (and the exact pi in fp64 - the float
        // constant alone put sinc(-pi) 1.4e-4 off), sin goes through ext_sin
        // and the quotient through ext_div.
        T px = sizeof(T) == 8 ? __realCast<T>(asdouble(0x54442D18u, 0x400921FBu)) * a : T(3.14159265358979f) * a;
        if (px == T(0.0)) return T(1.0);
        return T.ext_div(T.ext_sin(px), px);
    }

    public static T ext_entr(T a)
    {
        float x = a.toFloat();
        if (x > 0.0f) return T(-x * log(x));
        if (x == 0.0f) return T(0.0f);
        float zero = 0.0f;
        return T(-1.0f / zero);
    }

    // log-gamma: Lanczos approximation (g = 7, 9-term series), reflection formula for z < 0.5
    static float _lgamma_lanczos(float z0)
    {
        const float PI = 3.14159265358979f;
        bool reflect = z0 < 0.5f;
        float z = (reflect ? (1.0f - z0) : z0) - 1.0f;
        float t = z + 7.5f;
        float a = 0.99999999999980993f
            + 676.5203681218851f / (z + 1.0f) - 1259.1392167224028f / (z + 2.0f)
            + 771.32342877765313f / (z + 3.0f) - 176.61502916214059f / (z + 4.0f)
            + 12.507343278686905f / (z + 5.0f) - 0.13857109526572012f / (z + 6.0f)
            + 9.9843695780195716e-6f / (z + 7.0f) + 1.5056327351493116e-7f / (z + 8.0f);
        float lg = 0.5f * log(2.0f * PI) + (z + 0.5f) * log(t) - t + log(a);
        if (reflect) return log(PI / abs(sin(PI * z0))) - lg;
        return lg;
    }

    public static T ext_lgamma(T a)
    {
        float x = a.toFloat();
        if (x <= 0.0f && x == floor(x)) { float zero = 0.0f; return T(1.0f / zero); }
        return T(_lgamma_lanczos(x));
    }

    // digamma: asymptotic (Stirling) series with Bernoulli terms 1/12, 1/120, 1/252, shifted to
    // x >= 6 by the recurrence psi(x) = psi(x+1) - 1/x, plus reflection for x < 0.5
    public static T ext_digamma(T a)
    {
        float x0 = a.toFloat();
        const float PI = 3.14159265358979f;
        if (x0 <= 0.0f && x0 == floor(x0)) return T(x0 == 0.0f ? asfloat(0xff800000u) : asfloat(0x7fc00000u));

        bool reflect = x0 < 0.5f;
        float x = reflect ? (1.0f - x0) : x0;
        float result = 0.0f;
        [loop] for (int i = 0; i < 8; i++) { if (x >= 6.0f) break; result -= 1.0f / x; x += 1.0f; }

        float inv = 1.0f / x;
        float inv2 = inv * inv;
        result += log(x) - 0.5f * inv - inv2 * (1.0f / 12.0f - inv2 * (1.0f / 120.0f - inv2 / 252.0f));
        if (reflect) result -= PI / tan(PI * x0);
        return T(result);
    }

    // modified Bessel I0 scaled by exp(-|x|): Abramowitz & Stegun 9.8.1/9.8.2 polynomial approximation
    // (split at |x| = 3.75). Above the split the formula carries exp(|x|) as a factor, so the scaled
    // form drops it rather than multiplying an overflowed I0 by exp(-|x|).
    static float _i0e(float ax)
    {
        if (ax < 3.75f)
        {
            float t = (ax / 3.75f);
            t = t * t;
            return exp(-ax) * (1.0f + t * (3.5156229f + t * (3.0899424f + t * (1.2067492f + t * (0.2659732f + t * (0.0360768f + t * 0.0045813f))))));
        }
        float t = 3.75f / ax;
        return (0.39894228f + t * (0.01328592f + t * (0.00225319f + t * (-0.00157565f + t * (0.00916281f + t * (-0.02057706f + t * (0.02635537f + t * (-0.01647633f + t * 0.00392377f)))))))) / sqrt(ax);
    }

    // modified Bessel I1 scaled by exp(-|x|), for |x|: Abramowitz & Stegun 9.8.3/9.8.4, as _i0e
    static float _i1e(float ax)
    {
        if (ax < 3.75f)
        {
            float t = (ax / 3.75f);
            t = t * t;
            return exp(-ax) * ax * (0.5f + t * (0.87890594f + t * (0.51498869f + t * (0.15084934f + t * (0.02658733f + t * (0.00301532f + t * 0.00032411f))))));
        }
        float t = 3.75f / ax;
        return (0.39894228f + t * (-0.03988024f + t * (-0.00362018f + t * (0.00163801f + t * (-0.01031555f + t * (0.02282967f + t * (-0.02895312f + t * (0.01787654f + t * (-0.00420059f))))))))) / sqrt(ax);
    }

    public static T ext_i0(T a)
    {
        float ax = abs(a.toFloat());
        if (ax < 3.75f) return T(_i0e(ax) * exp(ax));
        return T(exp(ax) * _i0e(ax));
    }

    public static T ext_i1(T a)
    {
        float x = a.toFloat();
        float r = exp(abs(x)) * _i1e(abs(x));
        return T(x < 0.0f ? -r : r);
    }

    public static T ext_i0e(T a) { return T(_i0e(abs(a.toFloat()))); }

    public static T ext_i1e(T a)
    {
        float x = a.toFloat();
        float r = _i1e(abs(x));
        return T(x < 0.0f ? -r : r);
    }

    // scaled, so x * x + y * y can't overflow or underflow; infinity wins even over NaN, as in std::hypot
    public static T ext_hypot(T a, T b)
    {
        if (sizeof(T) < 4) return T(float.ext_hypot(a.toFloat(), b.toFloat()));
        T x = ext_abs(a);
        T y = ext_abs(b);
        if (isinf(x) || isinf(y)) return T(1.0) / T(0.0);
        if (isnan(x) || isnan(y)) return x + y;
        // OpFMax/OpFMin flush f32 subnormals on RADV (v_max_f32/v_min_f32 run
        // in denorm-flush mode), so the magnitudes are picked with
        // compare+select: the comparison may flush its operands, but the
        // selected register keeps the subnormal bits. A flushed pair only ties
        // (both read 0), where either operand works, and a subnormal never
        // wins over a normal, so the fallthrough keeps m as the true maximum.
        bool xg = x >= y;
        T m = xg ? x : y;
        T n = xg ? y : x;
        if (sizeof(T) == 8)
        {
            // RADV flushes f64 subnormals in value comparisons, so the zero
            // test reads the bits; a subnormal magnitude scales both parts by
            // 2^54 into the normal range, where the ratio divide and the
            // product cannot flush, and scales the result back exactly
            uint zlo, zhi;
            asuint(__realCast<double>(m), zlo, zhi);
            if (zlo == 0u && (zhi & 0x7FFFFFFFu) == 0) return T(0);
            if ((zhi & 0x7FF00000u) == 0)
            {
                T up = __realCast<T>(asdouble(0u, uint32_t((1023 + 54) << 20)));
                T mm = (m * up >= n * up) ? m * up : n * up;
                T r = (n * up) / mm;
                return mm * sqrt(T(1) + r * r) / up;
            }
        }
        else
        {
            // RADV flushes f32 subnormals in value comparisons (m == 0 fires
            // for 1e-38), so the zero test reads the bits; a subnormal
            // magnitude goes through f64, where the ratio divide never
            // flushes and the narrowing rounds once at the end
            if ((asuint(m.toFloat()) & 0x7FFFFFFFu) == 0) return T(0);
            uint um = asuint(m.toFloat());
            if ((um & 0x7F800000u) == 0)
            {
                double dm = f32_to_f64_exact(m.toFloat());
                double t = f32_to_f64_exact(n.toFloat()) / dm;
                return T(float(f64_to_f32_exact(dm * sqrt(1.0 + t * t))));
            }
        }
        // scaled by 2^-32 near the top of the range: GPUs divide via 1 / m, which flushes to zero once it's subnormal
        T scale = m > T(1.0e30) ? T(2.3283064365386963e-10) : T(1);
        T r = (n * scale) / (m * scale);
        return m * sqrt(T(1) + r * r);
    }
    public static T ext_xlogy(T a, T b) { if (isnan(a)) return a; if (a == T(0)) return T(0); return a * ext_log(b); }
    public static T ext_logaddexp(T a, T b) { T m = max(a, b); T n = min(a, b); if (isinf(m)) return m; return m + ext_log1p(ext_exp(n - m)); }
    public static T ext_logaddexp2(T a, T b) { T m = max(a, b); T n = min(a, b); if (isinf(m)) return m; return m + ext_log2(T(1) + ext_exp2(n - m)); }

    // the exact (erf) form, as torch computes gelu with approximate='none'
    public static T ext_gelu(T a) { return T(0.5) * a * (T(1.0) + ext_erf(a * T(0.7071067811865476))); }
}

public extension<T : __BuiltinIntegerType> T : IDtypeOps
{
    static bool _is_signed() { return T(-1) < T(0); }

    public static T ext_pow_exact(T a, T b) { return ext_pow(a, b); }

    // the sign bit for a signed T, and 0 for an unsigned one
    static T _sign_bit() { return _is_signed() ? T(T(1) << (sizeof(T) * 8 - 1)) : T(0); }

    // integer pow by squaring. A negative exponent cannot produce a fraction, so
    // it collapses to zero except where the base is its own reciprocal (+-1).
    public static T ext_pow(T a, T b)
    {
        // keep the exponent in T: a generic integer can't be converted to int32_t
        T e = b;
        if (e < T(0))
        {
            if (a == T(1)) return T(1);
            if (a == T(-1)) return ((e & T(1)) != T(0)) ? T(-1) : T(1);
            return T(0);
        }

        T res = T(1);
        T a_val = a;
        while (e > T(0))
        {
            if ((e & T(1)) != T(0)) res *= a_val;
            a_val *= a_val;
            e >>= 1;
        }
        return res;
    }

    public static T ext_max(T a, T b) { return max(a, b); }
    public static T ext_min(T a, T b) { return min(a, b); }
    public static T ext_zero() { return T(0); }
    public static T ext_one() { return T(1); }

    public static T ext_lowest() { return _sign_bit(); }
    public static T ext_highest() { return ~_sign_bit(); }

    public static T ext_neg(T a) { return -a; }
    public static T ext_threshold_backward(T grad, T self, T threshold) { return (self > threshold) ? grad : T(0); }
    public static T ext_add(T a, T b) { return a + b; }
    public static T ext_sub(T a, T b) { return a - b; }
    public static T ext_mul(T a, T b) { return a * b; }
    public static T ext_div(T a, T b) { return a / b; }

    // integers are already whole, so rounding is the identity and frac is zero
    public static T ext_floor(T a) { return a; }
    public static T ext_ceil(T a) { return a; }
    public static T ext_trunc(T a) { return a; }
    public static T ext_round(T a) { return a; }
    public static T ext_frac(T a) { return T(0); }

    // written out rather than calling abs(), which is not defined for unsigned types
    public static T ext_abs(T a) { return (a < T(0)) ? -a : a; }
    public static T ext_sign(T a) { return (a > T(0)) ? T(1) : ((a < T(0)) ? T(-1) : T(0)); }

    public static T ext_fmax(T a, T b) { return max(a, b); }
    public static T ext_fmin(T a, T b) { return min(a, b); }
    public static T ext_fmod(T a, T b) { if (b == T(0)) return T(0); return a % b; }

    // remainder takes the sign of the divisor where fmod takes the dividend's;
    // for unsigned T neither operand is ever negative, so the fixup never fires
    public static T ext_remainder(T a, T b)
    {
        if (b == T(0)) return T(0);
        T r = a % b;
        if (r != T(0) && ((r < T(0)) != (b < T(0)))) r += b;
        return r;
    }

    // truncation rounds toward zero, so a nonzero remainder with differing signs is one too high
    public static T ext_floor_divide(T a, T b)
    {
        if (b == T(0)) return T(0);
        T q = a / b;
        if ((a < T(0)) != (b < T(0)) && a % b != T(0)) q -= T(1);
        return q;
    }

    public static bool ext_eq(T a, T b) { return a == b; }
    public static bool ext_ne(T a, T b) { return a != b; }
    public static bool ext_lt(T a, T b) { return a < b; }
    public static bool ext_le(T a, T b) { return a <= b; }
    public static bool ext_gt(T a, T b) { return a > b; }
    public static bool ext_ge(T a, T b) { return a >= b; }
    public static bool ext_nonzero(T a) { return a != T(0); }
    public static bool ext_isnan(T a) { return false; }  // integers have no NaN

    // float-only ops, computed in float32 (the host never sends integers here)

    // __realCast picks the signed or unsigned conversion; int64_t bridges back
    static float _to_f32(T a) { return __realCast<float>(a); }
    static T _from_f32(float v) { return T(int64_t(v)); }

    public static T ext_atan2(T a, T b) { return _from_f32(float.ext_atan2(_to_f32(a), _to_f32(b))); }
    public static T ext_exp(T a) { return _from_f32(float.ext_exp(_to_f32(a))); }
    public static T ext_log(T a) { return _from_f32(float.ext_log(_to_f32(a))); }
    public static T ext_sqrt(T a) { return _from_f32(float.ext_sqrt(_to_f32(a))); }
    public static T ext_reciprocal(T a) { return _from_f32(float.ext_reciprocal(_to_f32(a))); }
    public static T ext_sin(T a) { return _from_f32(float.ext_sin(_to_f32(a))); }
    public static T ext_cos(T a) { return _from_f32(float.ext_cos(_to_f32(a))); }
    public static T ext_tan(T a) { return _from_f32(float.ext_tan(_to_f32(a))); }
    public static T ext_asin(T a) { return _from_f32(float.ext_asin(_to_f32(a))); }
    public static T ext_acos(T a) { return _from_f32(float.ext_acos(_to_f32(a))); }
    public static T ext_atan(T a) { return _from_f32(float.ext_atan(_to_f32(a))); }
    public static T ext_sinh(T a) { return _from_f32(float.ext_sinh(_to_f32(a))); }
    public static T ext_cosh(T a) { return _from_f32(float.ext_cosh(_to_f32(a))); }
    public static T ext_tanh(T a) { return _from_f32(float.ext_tanh(_to_f32(a))); }
    public static T ext_exp2(T a) { return _from_f32(float.ext_exp2(_to_f32(a))); }
    public static T ext_log2(T a) { return _from_f32(float.ext_log2(_to_f32(a))); }
    public static T ext_log10(T a) { return _from_f32(float.ext_log10(_to_f32(a))); }
    public static T ext_expm1(T a) { return _from_f32(float.ext_expm1(_to_f32(a))); }
    public static T ext_log1p(T a) { return _from_f32(float.ext_log1p(_to_f32(a))); }
    public static T ext_rsqrt(T a) { return _from_f32(float.ext_rsqrt(_to_f32(a))); }
    public static T ext_sigmoid(T a) { return _from_f32(float.ext_sigmoid(_to_f32(a))); }
    public static T ext_asinh(T a) { return _from_f32(float.ext_asinh(_to_f32(a))); }
    public static T ext_acosh(T a) { return _from_f32(float.ext_acosh(_to_f32(a))); }
    public static T ext_atanh(T a) { return _from_f32(float.ext_atanh(_to_f32(a))); }
    public static T ext_deg2rad(T a) { return _from_f32(float.ext_deg2rad(_to_f32(a))); }
    public static T ext_rad2deg(T a) { return _from_f32(float.ext_rad2deg(_to_f32(a))); }
    public static T ext_erf(T a) { return _from_f32(float.ext_erf(_to_f32(a))); }
    public static T ext_erfc(T a) { return _from_f32(float.ext_erfc(_to_f32(a))); }
    public static T ext_erfcx(T a) { return _from_f32(float.ext_erfcx(_to_f32(a))); }
    public static T ext_log_ndtr(T a) { return _from_f32(float.ext_log_ndtr(_to_f32(a))); }
    public static T ext_erfinv(T a) { return _from_f32(float.ext_erfinv(_to_f32(a))); }
    public static T ext_sinc(T a) { return _from_f32(float.ext_sinc(_to_f32(a))); }
    public static T ext_entr(T a) { return _from_f32(float.ext_entr(_to_f32(a))); }
    public static T ext_lgamma(T a) { return _from_f32(float.ext_lgamma(_to_f32(a))); }
    public static T ext_digamma(T a) { return _from_f32(float.ext_digamma(_to_f32(a))); }
    public static T ext_i0(T a) { return _from_f32(float.ext_i0(_to_f32(a))); }
    public static T ext_i1(T a) { return _from_f32(float.ext_i1(_to_f32(a))); }
    public static T ext_i0e(T a) { return _from_f32(float.ext_i0e(_to_f32(a))); }
    public static T ext_i1e(T a) { return _from_f32(float.ext_i1e(_to_f32(a))); }
    public static T ext_hypot(T a, T b) { return _from_f32(float.ext_hypot(_to_f32(a), _to_f32(b))); }
    public static T ext_xlogy(T a, T b) { return _from_f32(float.ext_xlogy(_to_f32(a), _to_f32(b))); }
    public static T ext_logaddexp(T a, T b) { return _from_f32(float.ext_logaddexp(_to_f32(a), _to_f32(b))); }
    public static T ext_logaddexp2(T a, T b) { return _from_f32(float.ext_logaddexp2(_to_f32(a), _to_f32(b))); }
    public static T ext_gelu(T a) { return _from_f32(float.ext_gelu(_to_f32(a))); }
}

public extension BFloat16 : IDtypeOps
{
    public static BFloat16 ext_pow(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_pow(float(a), float(b))); }
    public static BFloat16 ext_pow_exact(BFloat16 a, BFloat16 b) { return ext_pow(a, b); }
    public static BFloat16 ext_max(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_max(float(a), float(b))); }
    public static BFloat16 ext_min(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_min(float(a), float(b))); }
    public static BFloat16 ext_zero() { return BFloat16(0.0f); }
    public static BFloat16 ext_one() { return BFloat16(1.0f); }
    public static BFloat16 ext_lowest() { return BFloat16(float.ext_lowest()); }
    public static BFloat16 ext_highest() { return BFloat16(float.ext_highest()); }
    public static BFloat16 ext_neg(BFloat16 a) { return BFloat16(asfloat(asuint(float(a)) ^ 0x80000000u)); }
    public static BFloat16 ext_threshold_backward(BFloat16 grad, BFloat16 self, BFloat16 threshold) { return BFloat16(float.ext_threshold_backward(float(grad), float(self), float(threshold))); }
    public static BFloat16 ext_add(BFloat16 a, BFloat16 b) { return BFloat16(float(a) + float(b)); }
    public static BFloat16 ext_sub(BFloat16 a, BFloat16 b) { return BFloat16(float(a) - float(b)); }
    public static BFloat16 ext_mul(BFloat16 a, BFloat16 b) { return BFloat16(float(a) * float(b)); }
    public static BFloat16 ext_div(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_div(float(a), float(b))); }
    public static BFloat16 ext_floor(BFloat16 a) { return BFloat16(floor(float(a))); }
    public static BFloat16 ext_ceil(BFloat16 a) { return BFloat16(ceil(float(a))); }
    public static BFloat16 ext_trunc(BFloat16 a) { return BFloat16(trunc(float(a))); }
    public static BFloat16 ext_round(BFloat16 a) { return BFloat16(float.ext_round(float(a))); }
    public static BFloat16 ext_frac(BFloat16 a) { return BFloat16(float.ext_frac(float(a))); }
    public static BFloat16 ext_abs(BFloat16 a) { return BFloat16(abs(float(a))); }
    public static BFloat16 ext_sign(BFloat16 a) { return BFloat16(float.ext_sign(float(a))); }
    public static BFloat16 ext_fmax(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_fmax(float(a), float(b))); }
    public static BFloat16 ext_fmin(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_fmin(float(a), float(b))); }
    public static BFloat16 ext_fmod(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_fmod(float(a), float(b))); }
    public static BFloat16 ext_remainder(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_remainder(float(a), float(b))); }
    public static BFloat16 ext_floor_divide(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_floor_divide(float(a), float(b))); }
    public static bool ext_eq(BFloat16 a, BFloat16 b) { return float(a) == float(b); }
    public static bool ext_ne(BFloat16 a, BFloat16 b) { return float(a) != float(b); }
    public static bool ext_lt(BFloat16 a, BFloat16 b) { return float(a) < float(b); }
    public static bool ext_le(BFloat16 a, BFloat16 b) { return float(a) <= float(b); }
    public static bool ext_gt(BFloat16 a, BFloat16 b) { return float(a) > float(b); }
    public static bool ext_ge(BFloat16 a, BFloat16 b) { return float(a) >= float(b); }
    public static bool ext_nonzero(BFloat16 a) { return float(a) != 0.0f; }
    public static bool ext_isnan(BFloat16 a) { return isnan(float(a)); }
    public static BFloat16 ext_atan2(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_atan2(float(a), float(b))); }
    public static BFloat16 ext_exp(BFloat16 a) { return BFloat16(float.ext_exp(float(a))); }
    public static BFloat16 ext_log(BFloat16 a) { return BFloat16(float.ext_log(float(a))); }
    public static BFloat16 ext_sqrt(BFloat16 a) { return BFloat16(float.ext_sqrt(float(a))); }
    public static BFloat16 ext_reciprocal(BFloat16 a) { return BFloat16(float.ext_reciprocal(float(a))); }
    public static BFloat16 ext_sin(BFloat16 a) { return BFloat16(float.ext_sin(float(a))); }
    public static BFloat16 ext_cos(BFloat16 a) { return BFloat16(float.ext_cos(float(a))); }
    public static BFloat16 ext_tan(BFloat16 a) { return BFloat16(float.ext_tan(float(a))); }
    public static BFloat16 ext_asin(BFloat16 a) { return BFloat16(float.ext_asin(float(a))); }
    public static BFloat16 ext_acos(BFloat16 a) { return BFloat16(float.ext_acos(float(a))); }
    public static BFloat16 ext_atan(BFloat16 a) { return BFloat16(float.ext_atan(float(a))); }
    public static BFloat16 ext_sinh(BFloat16 a) { return BFloat16(float.ext_sinh(float(a))); }
    public static BFloat16 ext_cosh(BFloat16 a) { return BFloat16(float.ext_cosh(float(a))); }
    public static BFloat16 ext_tanh(BFloat16 a) { return BFloat16(float.ext_tanh(float(a))); }
    public static BFloat16 ext_exp2(BFloat16 a) { return BFloat16(float.ext_exp2(float(a))); }
    public static BFloat16 ext_log2(BFloat16 a) { return BFloat16(float.ext_log2(float(a))); }
    public static BFloat16 ext_log10(BFloat16 a) { return BFloat16(float.ext_log10(float(a))); }
    public static BFloat16 ext_expm1(BFloat16 a) { return BFloat16(float.ext_expm1(float(a))); }
    public static BFloat16 ext_log1p(BFloat16 a) { return BFloat16(float.ext_log1p(float(a))); }
    public static BFloat16 ext_rsqrt(BFloat16 a) { return BFloat16(float.ext_rsqrt(float(a))); }
    public static BFloat16 ext_sigmoid(BFloat16 a) { return BFloat16(float.ext_sigmoid(float(a))); }
    public static BFloat16 ext_asinh(BFloat16 a) { return BFloat16(float.ext_asinh(float(a))); }
    public static BFloat16 ext_acosh(BFloat16 a) { return BFloat16(float.ext_acosh(float(a))); }
    public static BFloat16 ext_atanh(BFloat16 a) { return BFloat16(float.ext_atanh(float(a))); }
    public static BFloat16 ext_deg2rad(BFloat16 a) { return BFloat16(float.ext_deg2rad(float(a))); }
    public static BFloat16 ext_rad2deg(BFloat16 a) { return BFloat16(float.ext_rad2deg(float(a))); }
    public static BFloat16 ext_erf(BFloat16 a) { return BFloat16(float.ext_erf(float(a))); }
    public static BFloat16 ext_erfc(BFloat16 a) { return BFloat16(float.ext_erfc(float(a))); }
    public static BFloat16 ext_erfcx(BFloat16 a) { return BFloat16(float.ext_erfcx(float(a))); }
    public static BFloat16 ext_log_ndtr(BFloat16 a) { return BFloat16(float.ext_log_ndtr(float(a))); }
    public static BFloat16 ext_erfinv(BFloat16 a) { return BFloat16(float.ext_erfinv(float(a))); }
    public static BFloat16 ext_sinc(BFloat16 a) { return BFloat16(float.ext_sinc(float(a))); }
    public static BFloat16 ext_entr(BFloat16 a) { return BFloat16(float.ext_entr(float(a))); }
    public static BFloat16 ext_lgamma(BFloat16 a) { return BFloat16(float.ext_lgamma(float(a))); }
    public static BFloat16 ext_digamma(BFloat16 a) { return BFloat16(float.ext_digamma(float(a))); }
    public static BFloat16 ext_i0(BFloat16 a) { return BFloat16(float.ext_i0(float(a))); }
    public static BFloat16 ext_i1(BFloat16 a) { return BFloat16(float.ext_i1(float(a))); }
    public static BFloat16 ext_i0e(BFloat16 a) { return BFloat16(float.ext_i0e(float(a))); }
    public static BFloat16 ext_i1e(BFloat16 a) { return BFloat16(float.ext_i1e(float(a))); }
    public static BFloat16 ext_hypot(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_hypot(float(a), float(b))); }
    public static BFloat16 ext_xlogy(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_xlogy(float(a), float(b))); }
    public static BFloat16 ext_logaddexp(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_logaddexp(float(a), float(b))); }
    public static BFloat16 ext_logaddexp2(BFloat16 a, BFloat16 b) { return BFloat16(float.ext_logaddexp2(float(a), float(b))); }
    public static BFloat16 ext_gelu(BFloat16 a) { return BFloat16(float.ext_gelu(float(a))); }
}


/*
The 16-bit float dtypes of the storage-only devices.

A device can expose `storageBuffer16BitAccess` (VK_KHR_16bit_storage) without
fp16/bf16 arithmetic (`shaderFloat16`, `VK_KHR_shader_bfloat16`): the RX 580
does exactly that, and RADV executes slangc's native `BFloat16` SPIR-V
incorrectly even when it accepts the module. On such devices fp16/bf16 tensors
live as raw 16-bit patterns and every kernel computes in float32:

    T.toAccum()          bits -> float32        (h2f / bf2f)
    T.fromAccum(v)       float32 -> bits        (f2h RNE / f2bf RNE)

The conversions are pure integer bit math - no `half`/`BFloat16` value ever
exists in the shader, so no `Float16` capability and no `SPV_KHR_bfloat16`
extension end up in the SPIR-V. f2h is round-to-nearest-even including the
subnormal range (verified against the IEEE host conversion over all 2^16
patterns and a full fp32 sweep); f2bf matches the CPU's c10::BFloat16 cast.

The structs implement ITorchVulkan through one shared IDtypeOps extension:
every elementwise op widens both operands to float32, applies the float32 op
and narrows the result back, which is what the CPU's opmath does for 16-bit
floats. Kernels that only load, store and convert run the generic kernel
sources unchanged; kernels that index a `vector<T, VEC>` switch on `T.isStorage()`
and walk the same bytes through a `vector<uint16_t, VEC>` load plus `T.fromBits`.
*/

// --- fp16 bits <-> float32 ---------------------------------------------------
public float h2f(uint16_t bits)
{
    uint h = uint(bits);
    uint sign = (h & 0x8000) << 16;
    uint exp16 = (h >> 10) & 0x1F;
    uint man16 = h & 0x03FF;
    if (exp16 == 0)
    {
        if (man16 == 0) return asfloat(sign);
        // subnormal: normalize, value = man16 * 2^-24 = 1.m * 2^(msb - 24)
        uint b = firstbithigh(man16);          // 0..9
        return asfloat(sign | ((103 + b) << 23) | ((man16 << (23 - b)) & 0x7FFFFF));
    }
    if (exp16 == 31) return asfloat(sign | 0x7F800000 | (man16 << 13));
    return asfloat(sign | ((exp16 + 112) << 23) | (man16 << 13));
}

public uint16_t f2h(float v)
{
    uint x = asuint(v);
    uint sign = (x >> 16) & 0x8000;
    uint a = x & 0x7FFFFFFF;
    if (a > 0x7F800000) return uint16_t(0x7E00);            // NaN -> the CPU's canonical half NaN
    if (a == 0x7F800000) return uint16_t(sign | 0x7C00);    // +-inf
    if (a >= 0x47800000) return uint16_t(sign | 0x7C00);    // overflow -> inf (RNE)
    int exp = int(a >> 23) - 127 + 15;
    uint man = a & 0x7FFFFF;
    if (exp <= 0)
    {
        if (exp < -10) return uint16_t(sign);               // below half's subnormal range -> 0
        man |= 0x800000;
        uint shift = uint(14 - exp);
        uint man16 = man >> shift;
        uint rem = man & ((1u << shift) - 1);
        uint half_ulp = 1u << (shift - 1);
        if (rem > half_ulp || (rem == half_ulp && (man16 & 1) != 0)) man16++;
        return uint16_t(sign | man16);                      // a 0x400 carry is exp16 = 1, man = 0
    }
    uint man16 = man >> 13;
    uint rem = man & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (man16 & 1) != 0))
    {
        man16++;
        // the 10-bit mantissa overflows into the exponent field's lowest bit:
        // 0x400 written through the OR would collide with an odd exponent's
        // bit 10 and the carry would be lost (the result came out at half)
        if (man16 == 0x400) { man16 = 0; exp++; }
    }
    return uint16_t(sign | (uint(exp) << 10) | man16);
}

// --- bf16 bits <-> float32 ---------------------------------------------------
public float bf2f(uint16_t bits) { return asfloat(uint(bits) << 16); }

// round to nearest even on the lower 16 bits, as the CPU's float -> bfloat16 cast does
public uint16_t f2bf(float v)
{
    uint x = asuint(v);
    return uint16_t((x + 0x7FFF + ((x >> 16) & 1)) >> 16);
}

// --- the dtype structs -------------------------------------------------------
// inherits ITorchVulkan: a struct conforming to IStorageFloat is a full
// kernel dtype (Accum, toAccum, IDtypeOps via the extension below, ICastable)
public interface IStorageFloat : ITorchVulkan
{
    // the storage dtypes all accumulate in float32; Accum keeps ITorchVulkan's
    // declared bound so the generic bodies that pass it around stay valid
    static This fromBits(uint16_t bits);
}

public struct HalfStorage : IStorageFloat, ICastWide
{
    public uint16_t bits;
    public float toAccum() { return h2f(bits); }
    public static HalfStorage fromAccum(float v) { return HalfStorage(f2h(v)); }
    public static HalfStorage fromBits(uint16_t v) { return HalfStorage(v); }
    public static override bool isStorage() { return true; }

    public typealias Accum = float;
    public typealias Wide = float;
    // the wide loads walk the buffer as raw 16-bit patterns
    public typealias Vec = uint16_t;
    public static float accumFromRaw(uint16_t raw) { return h2f(raw); }
    public uint16_t toVec() { return bits; }
    public static HalfStorage fromVec(uint16_t raw) { return HalfStorage(raw); }
    // 8 raw 16-bit elements from one 16-byte dword group: element 2j is the
    // low half of dword j, 2j+1 the high half. h2f stays per element (its
    // subnormal/inf fixups are branches), but the picks are compile-time
    // swizzles, so the whole thing is straight-line code with no scratch.
    public static Group8<float> accumGroup8(HalfStorage* p, uint64_t g)
    {
        vector<uint32_t, 4> d = *((vector<uint32_t, 4>*)(p + g * 8));
        Group8<float> r;
        r.lo = vector<float, 4>(h2f(uint16_t(d[0] & 0xFFFF)), h2f(uint16_t(d[1] & 0xFFFF)),
                                h2f(uint16_t(d[2] & 0xFFFF)), h2f(uint16_t(d[3] & 0xFFFF)));
        r.hi = vector<float, 4>(h2f(uint16_t(d[0] >> 16)), h2f(uint16_t(d[1] >> 16)),
                                h2f(uint16_t(d[2] >> 16)), h2f(uint16_t(d[3] >> 16)));
        return r;
    }

    public float widen() { return h2f(bits); }
    public static HalfStorage castFromI64(int64_t v) { return HalfStorage(f2h(float(v))); }
    public static HalfStorage castFromU64(uint64_t v) { return HalfStorage(f2h(float(v))); }
    public static HalfStorage castFromF32(float v) { return HalfStorage(f2h(v)); }
    public static HalfStorage castFromF64(double v) { return HalfStorage(f2h(float(v))); }

    public D narrow<D : ICastable>() { return D.castFromF32(this.toAccum()); }
}

public struct BFloat16Storage : IStorageFloat, ICastWide
{
    public uint16_t bits;
    public float toAccum() { return bf2f(bits); }
    public static BFloat16Storage fromAccum(float v) { return BFloat16Storage(f2bf(v)); }
    public static BFloat16Storage fromBits(uint16_t v) { return BFloat16Storage(v); }
    public static override bool isStorage() { return true; }

    public typealias Accum = float;
    public typealias Wide = float;
    // the wide loads walk the buffer as raw 16-bit patterns
    public typealias Vec = uint16_t;
    public static float accumFromRaw(uint16_t raw) { return bf2f(raw); }
    public uint16_t toVec() { return bits; }
    public static BFloat16Storage fromVec(uint16_t raw) { return BFloat16Storage(raw); }
    // bf2f is a pure bit move (the exponent sits at the fp32 position), so a
    // dword group dequantizes as two whole-vector ops: the even elements are
    // the dwords shifted left, the odd ones the dwords masked to the fp32
    // exponent/mantissa field.
    public static Group8<float> accumGroup8(BFloat16Storage* p, uint64_t g)
    {
        vector<uint32_t, 4> d = *((vector<uint32_t, 4>*)(p + g * 8));
        Group8<float> r;
        r.lo = asfloat(d << 16);
        r.hi = asfloat(d & 0xFFFF0000u);
        return r;
    }

    public float widen() { return bf2f(bits); }
    public static BFloat16Storage castFromI64(int64_t v) { return BFloat16Storage(f2bf(float(v))); }
    public static BFloat16Storage castFromU64(uint64_t v) { return BFloat16Storage(f2bf(float(v))); }
    public static BFloat16Storage castFromF32(float v) { return BFloat16Storage(f2bf(v)); }
    public static BFloat16Storage castFromF64(double v) { return BFloat16Storage(f2bf(float(v))); }

    public D narrow<D : ICastable>() { return D.castFromF32(this.toAccum()); }
}

// the widening of a storage dtype is always float32 (its Accum), so the narrow
// path is one castFromF32 - the float32 conformance of the destination dtype
// does the rest (castValue<HalfStorage, U>(v) == U.castFromF32(v.toAccum()))

// The two conformances are written out concretely (like the BFloat16 one above
// in dtype.slang): slangc's overload resolution hits an internal error when a
// generic extension calls an op through the associated Accum type, while
// `float.ext_X(...)` with concrete float arguments resolves everywhere.
public extension HalfStorage : IDtypeOps
{
    public static HalfStorage ext_pow(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_pow(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_pow_exact(HalfStorage a, HalfStorage b) { return ext_pow(a, b); }
    public static HalfStorage ext_max(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_max(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_min(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_min(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_zero() { return HalfStorage.fromAccum(0.0f); }
    public static HalfStorage ext_one() { return HalfStorage.fromAccum(1.0f); }
    public static HalfStorage ext_lowest() { return HalfStorage.fromAccum(float.ext_lowest()); }
    public static HalfStorage ext_highest() { return HalfStorage.fromAccum(float.ext_highest()); }
    public static HalfStorage ext_neg(HalfStorage a) { return HalfStorage.fromAccum(asfloat(asuint(a.toAccum()) ^ 0x80000000u)); }
    public static HalfStorage ext_threshold_backward(HalfStorage grad, HalfStorage self, HalfStorage threshold) { return HalfStorage.fromAccum(float.ext_threshold_backward(grad.toAccum(), self.toAccum(), threshold.toAccum())); }
    public static HalfStorage ext_add(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(a.toAccum() + b.toAccum()); }
    public static HalfStorage ext_sub(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(a.toAccum() - b.toAccum()); }
    public static HalfStorage ext_mul(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(a.toAccum() * b.toAccum()); }
    public static HalfStorage ext_div(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_div(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_floor(HalfStorage a) { return HalfStorage.fromAccum(floor(a.toAccum())); }
    public static HalfStorage ext_ceil(HalfStorage a) { return HalfStorage.fromAccum(ceil(a.toAccum())); }
    public static HalfStorage ext_trunc(HalfStorage a) { return HalfStorage.fromAccum(trunc(a.toAccum())); }
    public static HalfStorage ext_round(HalfStorage a) { return HalfStorage.fromAccum(float.ext_round(a.toAccum())); }
    public static HalfStorage ext_frac(HalfStorage a) { return HalfStorage.fromAccum(float.ext_frac(a.toAccum())); }
    public static HalfStorage ext_abs(HalfStorage a) { return HalfStorage.fromAccum(abs(a.toAccum())); }
    public static HalfStorage ext_sign(HalfStorage a) { return HalfStorage.fromAccum(float.ext_sign(a.toAccum())); }
    public static HalfStorage ext_fmax(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_fmax(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_fmin(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_fmin(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_fmod(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_fmod(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_remainder(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_remainder(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_floor_divide(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_floor_divide(a.toAccum(), b.toAccum())); }
    public static bool ext_eq(HalfStorage a, HalfStorage b) { return a.toAccum() == b.toAccum(); }
    public static bool ext_ne(HalfStorage a, HalfStorage b) { return a.toAccum() != b.toAccum(); }
    public static bool ext_lt(HalfStorage a, HalfStorage b) { return a.toAccum() < b.toAccum(); }
    public static bool ext_le(HalfStorage a, HalfStorage b) { return a.toAccum() <= b.toAccum(); }
    public static bool ext_gt(HalfStorage a, HalfStorage b) { return a.toAccum() > b.toAccum(); }
    public static bool ext_ge(HalfStorage a, HalfStorage b) { return a.toAccum() >= b.toAccum(); }
    public static bool ext_nonzero(HalfStorage a) { return a.toAccum() != 0.0f; }
    public static bool ext_isnan(HalfStorage a) { return isnan(a.toAccum()); }
    public static HalfStorage ext_atan2(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_atan2(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_exp(HalfStorage a) { return HalfStorage.fromAccum(float.ext_exp(a.toAccum())); }
    public static HalfStorage ext_log(HalfStorage a) { return HalfStorage.fromAccum(float.ext_log(a.toAccum())); }
    public static HalfStorage ext_sqrt(HalfStorage a) { return HalfStorage.fromAccum(float.ext_sqrt(a.toAccum())); }
    public static HalfStorage ext_reciprocal(HalfStorage a) { return HalfStorage.fromAccum(float.ext_reciprocal(a.toAccum())); }
    public static HalfStorage ext_sin(HalfStorage a) { return HalfStorage.fromAccum(float.ext_sin(a.toAccum())); }
    public static HalfStorage ext_cos(HalfStorage a) { return HalfStorage.fromAccum(float.ext_cos(a.toAccum())); }
    public static HalfStorage ext_tan(HalfStorage a) { return HalfStorage.fromAccum(float.ext_tan(a.toAccum())); }
    public static HalfStorage ext_asin(HalfStorage a) { return HalfStorage.fromAccum(float.ext_asin(a.toAccum())); }
    public static HalfStorage ext_acos(HalfStorage a) { return HalfStorage.fromAccum(float.ext_acos(a.toAccum())); }
    public static HalfStorage ext_atan(HalfStorage a) { return HalfStorage.fromAccum(float.ext_atan(a.toAccum())); }
    public static HalfStorage ext_sinh(HalfStorage a) { return HalfStorage.fromAccum(float.ext_sinh(a.toAccum())); }
    public static HalfStorage ext_cosh(HalfStorage a) { return HalfStorage.fromAccum(float.ext_cosh(a.toAccum())); }
    public static HalfStorage ext_tanh(HalfStorage a) { return HalfStorage.fromAccum(float.ext_tanh(a.toAccum())); }
    public static HalfStorage ext_exp2(HalfStorage a) { return HalfStorage.fromAccum(float.ext_exp2(a.toAccum())); }
    public static HalfStorage ext_log2(HalfStorage a) { return HalfStorage.fromAccum(float.ext_log2(a.toAccum())); }
    public static HalfStorage ext_log10(HalfStorage a) { return HalfStorage.fromAccum(float.ext_log10(a.toAccum())); }
    public static HalfStorage ext_expm1(HalfStorage a) { return HalfStorage.fromAccum(float.ext_expm1(a.toAccum())); }
    public static HalfStorage ext_log1p(HalfStorage a) { return HalfStorage.fromAccum(float.ext_log1p(a.toAccum())); }
    public static HalfStorage ext_rsqrt(HalfStorage a) { return HalfStorage.fromAccum(float.ext_rsqrt(a.toAccum())); }
    public static HalfStorage ext_sigmoid(HalfStorage a) { return HalfStorage.fromAccum(float.ext_sigmoid(a.toAccum())); }
    public static HalfStorage ext_asinh(HalfStorage a) { return HalfStorage.fromAccum(float.ext_asinh(a.toAccum())); }
    public static HalfStorage ext_acosh(HalfStorage a) { return HalfStorage.fromAccum(float.ext_acosh(a.toAccum())); }
    public static HalfStorage ext_atanh(HalfStorage a) { return HalfStorage.fromAccum(float.ext_atanh(a.toAccum())); }
    public static HalfStorage ext_deg2rad(HalfStorage a) { return HalfStorage.fromAccum(float.ext_deg2rad(a.toAccum())); }
    public static HalfStorage ext_rad2deg(HalfStorage a) { return HalfStorage.fromAccum(float.ext_rad2deg(a.toAccum())); }
    public static HalfStorage ext_erf(HalfStorage a) { return HalfStorage.fromAccum(float.ext_erf(a.toAccum())); }
    public static HalfStorage ext_erfc(HalfStorage a) { return HalfStorage.fromAccum(float.ext_erfc(a.toAccum())); }
    public static HalfStorage ext_erfcx(HalfStorage a) { return HalfStorage.fromAccum(float.ext_erfcx(a.toAccum())); }
    public static HalfStorage ext_log_ndtr(HalfStorage a) { return HalfStorage.fromAccum(float.ext_log_ndtr(a.toAccum())); }
    public static HalfStorage ext_erfinv(HalfStorage a) { return HalfStorage.fromAccum(float.ext_erfinv(a.toAccum())); }
    public static HalfStorage ext_sinc(HalfStorage a) { return HalfStorage.fromAccum(float.ext_sinc(a.toAccum())); }
    public static HalfStorage ext_entr(HalfStorage a) { return HalfStorage.fromAccum(float.ext_entr(a.toAccum())); }
    public static HalfStorage ext_lgamma(HalfStorage a) { return HalfStorage.fromAccum(float.ext_lgamma(a.toAccum())); }
    public static HalfStorage ext_digamma(HalfStorage a) { return HalfStorage.fromAccum(float.ext_digamma(a.toAccum())); }
    public static HalfStorage ext_i0(HalfStorage a) { return HalfStorage.fromAccum(float.ext_i0(a.toAccum())); }
    public static HalfStorage ext_i1(HalfStorage a) { return HalfStorage.fromAccum(float.ext_i1(a.toAccum())); }
    public static HalfStorage ext_i0e(HalfStorage a) { return HalfStorage.fromAccum(float.ext_i0e(a.toAccum())); }
    public static HalfStorage ext_i1e(HalfStorage a) { return HalfStorage.fromAccum(float.ext_i1e(a.toAccum())); }
    public static HalfStorage ext_hypot(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_hypot(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_xlogy(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_xlogy(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_logaddexp(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_logaddexp(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_logaddexp2(HalfStorage a, HalfStorage b) { return HalfStorage.fromAccum(float.ext_logaddexp2(a.toAccum(), b.toAccum())); }
    public static HalfStorage ext_gelu(HalfStorage a) { return HalfStorage.fromAccum(float.ext_gelu(a.toAccum())); }
}

public extension BFloat16Storage : IDtypeOps
{
    public static BFloat16Storage ext_pow(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_pow(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_pow_exact(BFloat16Storage a, BFloat16Storage b) { return ext_pow(a, b); }
    public static BFloat16Storage ext_max(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_max(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_min(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_min(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_zero() { return BFloat16Storage.fromAccum(0.0f); }
    public static BFloat16Storage ext_one() { return BFloat16Storage.fromAccum(1.0f); }
    public static BFloat16Storage ext_lowest() { return BFloat16Storage.fromAccum(float.ext_lowest()); }
    public static BFloat16Storage ext_highest() { return BFloat16Storage.fromAccum(float.ext_highest()); }
    public static BFloat16Storage ext_neg(BFloat16Storage a) { return BFloat16Storage.fromAccum(asfloat(asuint(a.toAccum()) ^ 0x80000000u)); }
    public static BFloat16Storage ext_threshold_backward(BFloat16Storage grad, BFloat16Storage self, BFloat16Storage threshold) { return BFloat16Storage.fromAccum(float.ext_threshold_backward(grad.toAccum(), self.toAccum(), threshold.toAccum())); }
    public static BFloat16Storage ext_add(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(a.toAccum() + b.toAccum()); }
    public static BFloat16Storage ext_sub(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(a.toAccum() - b.toAccum()); }
    public static BFloat16Storage ext_mul(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(a.toAccum() * b.toAccum()); }
    public static BFloat16Storage ext_div(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_div(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_floor(BFloat16Storage a) { return BFloat16Storage.fromAccum(floor(a.toAccum())); }
    public static BFloat16Storage ext_ceil(BFloat16Storage a) { return BFloat16Storage.fromAccum(ceil(a.toAccum())); }
    public static BFloat16Storage ext_trunc(BFloat16Storage a) { return BFloat16Storage.fromAccum(trunc(a.toAccum())); }
    public static BFloat16Storage ext_round(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_round(a.toAccum())); }
    public static BFloat16Storage ext_frac(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_frac(a.toAccum())); }
    public static BFloat16Storage ext_abs(BFloat16Storage a) { return BFloat16Storage.fromAccum(abs(a.toAccum())); }
    public static BFloat16Storage ext_sign(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_sign(a.toAccum())); }
    public static BFloat16Storage ext_fmax(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_fmax(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_fmin(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_fmin(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_fmod(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_fmod(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_remainder(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_remainder(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_floor_divide(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_floor_divide(a.toAccum(), b.toAccum())); }
    public static bool ext_eq(BFloat16Storage a, BFloat16Storage b) { return a.toAccum() == b.toAccum(); }
    public static bool ext_ne(BFloat16Storage a, BFloat16Storage b) { return a.toAccum() != b.toAccum(); }
    public static bool ext_lt(BFloat16Storage a, BFloat16Storage b) { return a.toAccum() < b.toAccum(); }
    public static bool ext_le(BFloat16Storage a, BFloat16Storage b) { return a.toAccum() <= b.toAccum(); }
    public static bool ext_gt(BFloat16Storage a, BFloat16Storage b) { return a.toAccum() > b.toAccum(); }
    public static bool ext_ge(BFloat16Storage a, BFloat16Storage b) { return a.toAccum() >= b.toAccum(); }
    public static bool ext_nonzero(BFloat16Storage a) { return a.toAccum() != 0.0f; }
    public static bool ext_isnan(BFloat16Storage a) { return isnan(a.toAccum()); }
    public static BFloat16Storage ext_atan2(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_atan2(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_exp(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_exp(a.toAccum())); }
    public static BFloat16Storage ext_log(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_log(a.toAccum())); }
    public static BFloat16Storage ext_sqrt(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_sqrt(a.toAccum())); }
    public static BFloat16Storage ext_reciprocal(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_reciprocal(a.toAccum())); }
    public static BFloat16Storage ext_sin(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_sin(a.toAccum())); }
    public static BFloat16Storage ext_cos(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_cos(a.toAccum())); }
    public static BFloat16Storage ext_tan(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_tan(a.toAccum())); }
    public static BFloat16Storage ext_asin(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_asin(a.toAccum())); }
    public static BFloat16Storage ext_acos(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_acos(a.toAccum())); }
    public static BFloat16Storage ext_atan(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_atan(a.toAccum())); }
    public static BFloat16Storage ext_sinh(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_sinh(a.toAccum())); }
    public static BFloat16Storage ext_cosh(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_cosh(a.toAccum())); }
    public static BFloat16Storage ext_tanh(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_tanh(a.toAccum())); }
    public static BFloat16Storage ext_exp2(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_exp2(a.toAccum())); }
    public static BFloat16Storage ext_log2(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_log2(a.toAccum())); }
    public static BFloat16Storage ext_log10(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_log10(a.toAccum())); }
    public static BFloat16Storage ext_expm1(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_expm1(a.toAccum())); }
    public static BFloat16Storage ext_log1p(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_log1p(a.toAccum())); }
    public static BFloat16Storage ext_rsqrt(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_rsqrt(a.toAccum())); }
    public static BFloat16Storage ext_sigmoid(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_sigmoid(a.toAccum())); }
    public static BFloat16Storage ext_asinh(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_asinh(a.toAccum())); }
    public static BFloat16Storage ext_acosh(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_acosh(a.toAccum())); }
    public static BFloat16Storage ext_atanh(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_atanh(a.toAccum())); }
    public static BFloat16Storage ext_deg2rad(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_deg2rad(a.toAccum())); }
    public static BFloat16Storage ext_rad2deg(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_rad2deg(a.toAccum())); }
    public static BFloat16Storage ext_erf(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_erf(a.toAccum())); }
    public static BFloat16Storage ext_erfc(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_erfc(a.toAccum())); }
    public static BFloat16Storage ext_erfcx(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_erfcx(a.toAccum())); }
    public static BFloat16Storage ext_log_ndtr(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_log_ndtr(a.toAccum())); }
    public static BFloat16Storage ext_erfinv(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_erfinv(a.toAccum())); }
    public static BFloat16Storage ext_sinc(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_sinc(a.toAccum())); }
    public static BFloat16Storage ext_entr(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_entr(a.toAccum())); }
    public static BFloat16Storage ext_lgamma(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_lgamma(a.toAccum())); }
    public static BFloat16Storage ext_digamma(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_digamma(a.toAccum())); }
    public static BFloat16Storage ext_i0(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_i0(a.toAccum())); }
    public static BFloat16Storage ext_i1(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_i1(a.toAccum())); }
    public static BFloat16Storage ext_i0e(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_i0e(a.toAccum())); }
    public static BFloat16Storage ext_i1e(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_i1e(a.toAccum())); }
    public static BFloat16Storage ext_hypot(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_hypot(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_xlogy(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_xlogy(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_logaddexp(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_logaddexp(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_logaddexp2(BFloat16Storage a, BFloat16Storage b) { return BFloat16Storage.fromAccum(float.ext_logaddexp2(a.toAccum(), b.toAccum())); }
    public static BFloat16Storage ext_gelu(BFloat16Storage a) { return BFloat16Storage.fromAccum(float.ext_gelu(a.toAccum())); }
}

// conversion between any two dtypes
__include "cast.slang";

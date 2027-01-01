// A pack/unpack immediately before a 16F image write can still truncate.
// Choose an exactly representable f32 first. A normal binary16 value
// keeps 10 of the 23 fraction bits. At a tie, the retained bit sets parity.
fn round_rgba_f16(input_rgba: vec4f) -> vec4f {
    let bits = bitcast<vec4u>(input_rgba);
    let magnitude = bits & vec4u(0x7fffffffu);
    let parity = (magnitude >> vec4u(13u)) & vec4u(1u);
    let normal = (magnitude + vec4u(4095u) + parity) & vec4u(0xffffe000u);

    // Below 2^-14 all representable values are integer multiples of 2^-24.
    let units = 16777216.0;
    let subnormal = bitcast<vec4u>(round(abs(input_rgba) * units) / units);
    let rounded = select(normal, subnormal, magnitude < vec4u(0x38800000u));
    let signed_bits = rounded | (bits & vec4u(0x80000000u));
    let value = bitcast<vec4f>(select(signed_bits, bits, magnitude >= vec4u(0x47800000u)));
    return vec4f(
        unpack2x16float(pack2x16float(value.xy)),
        unpack2x16float(pack2x16float(value.zw))
    );
}

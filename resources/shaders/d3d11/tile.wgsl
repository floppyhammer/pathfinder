// pathfinder/resources/shaders/d3d11/tile.wgsl
//
// Copyright © 2026 The Pathfinder Project Developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option.
//
// This file may not be copied, modified, or distributed
// except according to those terms.

struct Globals {
    uClearColor: vec4<f32>,
    uLoadAction: i32,
    uPad0: i32,
    uPad1: i32,
    uPad2: i32,
    uTileSize: vec2<f32>,
    uTextureMetadataSize: vec2<f32>,
    uFramebufferSize: vec2<f32>,
    uFramebufferTileSize: vec2<i32>,
    uMaskTextureSize0: vec2<f32>,
    uColorTextureSize0: vec2<f32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(1) @binding(0) var uDestImage: texture_storage_2d<rgba8unorm, read_write>;
@group(2) @binding(0) var uTextureMetadata: texture_2d<f32>;
@group(2) @binding(1) var uColorTexture0: texture_2d<f32>;
@group(2) @binding(2) var uMaskTexture0: texture_2d<f32>;
@group(2) @binding(3) var uGammaLUT: texture_2d<f32>;
@group(2) @binding(4) var smp: sampler;

struct Tiles {
    data: array<u32>,
};
@group(3) @binding(0) var<storage, read> bTiles: Tiles;

struct FirstTileMap {
    data: array<i32>,
};
@group(3) @binding(1) var<storage, read> bFirstTileMap: FirstTileMap;

const LOAD_ACTION_CLEAR: i32 = 0;
const LOAD_ACTION_LOAD: i32 = 1;

const TILE_FIELD_NEXT_TILE_ID: u32 = 0;
const TILE_FIELD_FIRST_FILL_ID: u32 = 1;
const TILE_FIELD_BACKDROP_ALPHA_TILE_ID: u32 = 2;
const TILE_FIELD_CONTROL: u32 = 3;

const FRAC_6_PI: f32 = 1.9098593171027443;
const FRAC_PI_3: f32 = 1.0471975511965976;

const TILE_CTRL_MASK_MASK: u32 = 0x3u;
const TILE_CTRL_MASK_WINDING: u32 = 0x1u;
const TILE_CTRL_MASK_EVEN_ODD: u32 = 0x2u;

const TILE_CTRL_MASK_0_SHIFT: u32 = 0u;

const COMBINER_CTRL_COLOR_COMBINE_MASK: i32 = 0x3;
const COMBINER_CTRL_COLOR_COMBINE_SRC_IN: i32 = 0x1;
const COMBINER_CTRL_COLOR_COMBINE_DEST_IN: i32 = 0x2;

const COMBINER_CTRL_FILTER_MASK: i32 = 0xf;
const COMBINER_CTRL_FILTER_RADIAL_GRADIENT: i32 = 0x1;
const COMBINER_CTRL_FILTER_TEXT: i32 = 0x2;
const COMBINER_CTRL_FILTER_BLUR: i32 = 0x3;
const COMBINER_CTRL_FILTER_COLOR_MATRIX: i32 = 0x4;

const COMBINER_CTRL_COMPOSITE_MASK: i32 = 0xf;
const COMBINER_CTRL_COMPOSITE_NORMAL: i32 = 0x0;
const COMBINER_CTRL_COMPOSITE_MULTIPLY: i32 = 0x1;
const COMBINER_CTRL_COMPOSITE_SCREEN: i32 = 0x2;
const COMBINER_CTRL_COMPOSITE_OVERLAY: i32 = 0x3;
const COMBINER_CTRL_COMPOSITE_DARKEN: i32 = 0x4;
const COMBINER_CTRL_COMPOSITE_LIGHTEN: i32 = 0x5;
const COMBINER_CTRL_COMPOSITE_COLOR_DODGE: i32 = 0x6;
const COMBINER_CTRL_COMPOSITE_COLOR_BURN: i32 = 0x7;
const COMBINER_CTRL_COMPOSITE_HARD_LIGHT: i32 = 0x8;
const COMBINER_CTRL_COMPOSITE_SOFT_LIGHT: i32 = 0x9;
const COMBINER_CTRL_COMPOSITE_DIFFERENCE: i32 = 0xa;
const COMBINER_CTRL_COMPOSITE_EXCLUSION: i32 = 0xb;
const COMBINER_CTRL_COMPOSITE_HUE: i32 = 0xc;
const COMBINER_CTRL_COMPOSITE_SATURATION: i32 = 0xd;
const COMBINER_CTRL_COMPOSITE_COLOR: i32 = 0xe;
const COMBINER_CTRL_COMPOSITE_LUMINOSITY: i32 = 0xf;

const COMBINER_CTRL_COLOR_FILTER_SHIFT: u32 = 4u;
const COMBINER_CTRL_COLOR_COMBINE_SHIFT: u32 = 8u;
const COMBINER_CTRL_COMPOSITE_SHIFT: u32 = 10u;

// Color combining
fn combineColor0(destColor: vec4<f32>, srcColor: vec4<f32>, op: i32) -> vec4<f32> {
    switch (op) {
        case 0x1: { // COMBINER_CTRL_COLOR_COMBINE_SRC_IN
            return vec4<f32>(srcColor.rgb, srcColor.a * destColor.a);
        }
        case 0x2: { // COMBINER_CTRL_COLOR_COMBINE_DEST_IN
            return vec4<f32>(destColor.rgb, srcColor.a * destColor.a);
        }
        default: { break; }
    }
    return destColor;
}

// Text filter
fn filterTextSample1Tap(offset: f32, colorTexture: texture_2d<f32>, colorTexCoord: vec2<f32>) -> f32 {
    return textureSampleLevel(colorTexture, smp, colorTexCoord + vec2<f32>(offset, 0.0), 0.0).r;
}

// Samples 9 taps around the current pixel.
fn filterTextSample9Tap(
    outAlphaLeft: ptr<function, vec4<f32>>,
    outAlphaCenter: ptr<function, f32>,
    outAlphaRight: ptr<function, vec4<f32>>,
    colorTexture: texture_2d<f32>,
    colorTexCoord: vec2<f32>,
    kernel: vec4<f32>,
    onePixel: f32
) {
    let wide: bool = kernel.x > 0.0;
    var leftVal0 = 0.0;
    if (wide) { leftVal0 = filterTextSample1Tap(-4.0 * onePixel, colorTexture, colorTexCoord); }

    *outAlphaLeft = vec4<f32>(
        leftVal0,
        filterTextSample1Tap(-3.0 * onePixel, colorTexture, colorTexCoord),
        filterTextSample1Tap(-2.0 * onePixel, colorTexture, colorTexCoord),
        filterTextSample1Tap(-1.0 * onePixel, colorTexture, colorTexCoord)
    );
    *outAlphaCenter = filterTextSample1Tap(0.0, colorTexture, colorTexCoord);

    var rightVal3 = 0.0;
    if (wide) { rightVal3 = filterTextSample1Tap(4.0 * onePixel, colorTexture, colorTexCoord); }

    *outAlphaRight = vec4<f32>(
        filterTextSample1Tap(1.0 * onePixel, colorTexture, colorTexCoord),
        filterTextSample1Tap(2.0 * onePixel, colorTexture, colorTexCoord),
        filterTextSample1Tap(3.0 * onePixel, colorTexture, colorTexCoord),
        rightVal3
    );
}

fn filterTextConvolve7Tap(alpha0: vec4<f32>, alpha1: vec3<f32>, kernel: vec4<f32>) -> f32 {
    return dot(alpha0, kernel) + dot(alpha1, kernel.zyx);
}

fn filterTextGammaCorrectChannel(bgColor: f32, fgColor: f32, gammaLUT: texture_2d<f32>) -> f32 {
    return textureSampleLevel(gammaLUT, smp, vec2<f32>(fgColor, 1.0 - bgColor), 0.0).r;
}

// `fgColor` is in linear space.
fn filterTextGammaCorrect(bgColor: vec3<f32>, fgColor: vec3<f32>, gammaLUT: texture_2d<f32>) -> vec3<f32> {
    return vec3<f32>(
        filterTextGammaCorrectChannel(bgColor.r, fgColor.r, gammaLUT),
        filterTextGammaCorrectChannel(bgColor.g, fgColor.g, gammaLUT),
        filterTextGammaCorrectChannel(bgColor.b, fgColor.b, gammaLUT)
    );
}

//                |
//  x          y          z          w
//  --------------+--------------------------------------------------------
//  filterParams0 | kernel[0]  kernel[1]  kernel[2]  kernel[3]
//  filterParams1 | bgColor.r  bgColor.g  bgColor.b  -
//  filterParams2 | fgColor.r  fgColor.g  fgColor.b  gammaCorrectionEnabled
fn filterText(
    colorTexCoord: vec2<f32>,
    colorTexture: texture_2d<f32>,
    gammaLUT: texture_2d<f32>,
    colorTextureSize: vec2<f32>,
    filterParams0: vec4<f32>,
    filterParams1: vec4<f32>,
    filterParams2: vec4<f32>
) -> vec4<f32> {
    // Unpack.
    let kernel: vec4<f32> = filterParams0;
    let bgColor: vec3<f32> = filterParams1.rgb;
    let fgColor: vec3<f32> = filterParams2.rgb;
    let gammaCorrectionEnabled: bool = filterParams2.a != 0.0;

    // Apply defringing if necessary.
    var alpha: vec3<f32>;
    if (kernel.w == 0.0) {
        alpha = textureSampleLevel(colorTexture, smp, colorTexCoord, 0.0).rrr;
    } else {
        var alphaLeft: vec4<f32>;
        var alphaRight: vec4<f32>;
        var alphaCenter: f32;
        filterTextSample9Tap(&alphaLeft, &alphaCenter, &alphaRight, colorTexture, colorTexCoord, kernel, 1.0 / colorTextureSize.x);
        let r: f32 = filterTextConvolve7Tap(alphaLeft, vec3<f32>(alphaCenter, alphaRight.xy), kernel);
        let g: f32 = filterTextConvolve7Tap(vec4<f32>(alphaLeft.yzw, alphaCenter), alphaRight.xyz, kernel);
        let b: f32 = filterTextConvolve7Tap(vec4<f32>(alphaLeft.zw, alphaCenter, alphaRight.x), alphaRight.yzw, kernel);
        alpha = vec3<f32>(r, g, b);
    }

    // Apply gamma correction if necessary.
    if (gammaCorrectionEnabled) {
        alpha = filterTextGammaCorrect(bgColor, alpha, gammaLUT);
    }

    // Finish.
    return vec4<f32>(mix(bgColor, fgColor, alpha), 1.0);
}

// Other filters

// This is based on Pixman (MIT license). Copy and pasting the excellent comment
// from there:
//
// Implementation of radial gradients following the PDF specification.
// See section 8.7.4.5.4 Type 3 (Radial) Shadings of the PDF Reference
// Manual (PDF 32000-1:2008 at the time of this writing).
//
// In the radial gradient problem we are given two circles (c₁,r₁) and
// (c₂,r₂) that define the gradient itself.
//
// Mathematically the gradient can be defined as the family of circles
//
//     ((1-t)·c₁ + t·(c₂), (1-t)·r₁ + t·r₂)
//
// excluding those circles whose radius would be < 0. When a point
// belongs to more than one circle, the one with a bigger t is the only
// one that contributes to its color. When a point does not belong
// to any of the circles, it is transparent black, i.e. RGBA (0, 0, 0, 0).
// Further limitations on the range of values for t are imposed when
// the gradient is not repeated, namely t must belong to [0,1].
//
// The graphical result is the same as drawing the valid (radius > 0)
// circles with increasing t in [-∞, +∞] (or in [0,1] if the gradient
// is not repeated) using SOURCE operator composition.
//
// It looks like a cone pointing towards the viewer if the ending circle
// is smaller than the starting one, a cone pointing inside the page if
// the starting circle is the smaller one and like a cylinder if they
// have the same radius.
//
// What we actually do is, given the point whose color we are interested
// in, compute the t values for that point, solving for t in:
//
//     length((1-t)·c₁ + t·(c₂) - p) = (1-t)·r₁ + t·r₂
//
// Let's rewrite it in a simpler way, by defining some auxiliary
// variables:
//
//     cd = c₂ - c₁
//     pd = p - c₁
//     dr = r₂ - r₁
//     length(t·cd - pd) = r₁ + t·dr
//
// which actually means
//
//     hypot(t·cdx - pdx, t·cdy - pdy) = r₁ + t·dr
//
// or
//
//     ⎷((t·cdx - pdx)² + (t·cdy - pdy)²) = r₁ + t·dr.
//
// If we impose (as stated earlier) that r₁ + t·dr ≥ 0, it becomes:
//
//     (t·cdx - pdx)² + (t·cdy - pdy)² = (r₁ + t·dr)²
//
// where we can actually expand the squares and solve for t:
//
//     t²cdx² - 2t·cdx·pdx + pdx² + t²cdy² - 2t·cdy·pdy + pdy² =
//       = r₁² + 2·r₁·t·dr + t²·dr²
//
//     (cdx² + cdy² - dr²)t² - 2(cdx·pdx + cdy·pdy + r₁·dr)t +
//         (pdx² + pdy² - r₁²) = 0
//
//     A = cdx² + cdy² - dr²
//     B = pdx·cdx + pdy·cdy + r₁·dr
//     C = pdx² + pdy² - r₁²
//     At² - 2Bt + C = 0
//
// The solutions (unless the equation degenerates because of A = 0) are:
//
//     t = (B ± ⎷(B² - A·C)) / A
//
// The solution we are going to prefer is the bigger one, unless the
// radius associated to it is negative (or it falls outside the valid t
// range).
//
// Additional observations (useful for optimizations):
// A does not depend on p
//
// A < 0 ⟺ one of the two circles completely contains the other one
//   ⟺ for every p, the radii associated with the two t solutions have
//       opposite sign
//
//                |
//  x           y           z               w
//  --------------+-----------------------------------------------------
//  filterParams0 | lineFrom.x  lineFrom.y  lineVector.x    lineVector.y
//  filterParams1 | radii.x     radii.y     uvOrigin.x      uvOrigin.y
//  filterParams2 | -           -           -               -
fn filterRadialGradient(
    colorTexCoord: vec2<f32>,
    colorTexture: texture_2d<f32>,
    colorTextureSize: vec2<f32>,
    fragCoord: vec2<f32>,
    framebufferSize: vec2<f32>,
    filterParams0: vec4<f32>,
    filterParams1: vec4<f32>
) -> vec4<f32> {
    let lineFrom: vec2<f32> = filterParams0.xy;
    let lineVector: vec2<f32> = filterParams0.zw;
    let radii: vec2<f32> = filterParams1.xy;
    let uvOrigin: vec2<f32> = filterParams1.zw;

    let dP: vec2<f32> = colorTexCoord - lineFrom;
    let dC: vec2<f32> = lineVector;
    let dR: f32 = radii.y - radii.x;

    let a: f32 = dot(dC, dC) - dR * dR;
    let b: f32 = dot(dP, dC) + radii.x * dR;
    let c: f32 = dot(dP, dP) - radii.x * radii.x;
    let discrim: f32 = b * b - a * c;

    var color: vec4<f32> = vec4<f32>(0.0);
    if (discrim != 0.0) {
        var ts: vec2<f32> = (sqrt(discrim) * vec2<f32>(1.0, -1.0) + vec2<f32>(b)) / vec2<f32>(a);
        if (ts.x > ts.y) {
            ts = ts.yx;
        }
        let t: f32 = select(ts.y, ts.x, ts.x >= 0.0);
        color = textureSampleLevel(colorTexture, smp, uvOrigin + vec2<f32>(t, 0.0), 0.0);
    }
    return color;
}

//                |
//  x             y             z             w
//  --------------+----------------------------------------------------
//  filterParams0 | srcOffset.x   srcOffset.y   support       -
//  filterParams1 | gaussCoeff.x  gaussCoeff.y  gaussCoeff.z  -
//  filterParams2 | -             -                 -             -
fn filterBlur(
    colorTexCoord: vec2<f32>,
    colorTexture: texture_2d<f32>,
    colorTextureSize: vec2<f32>,
    filterParams0: vec4<f32>,
    filterParams1: vec4<f32>
) -> vec4<f32> {
    // Unpack.
    let srcOffsetScale: vec2<f32> = filterParams0.xy / colorTextureSize;
    let support: i32 = i32(filterParams0.z);
    var gaussCoeff: vec3<f32> = filterParams1.xyz;

    // Set up our incremental calculation.
    var gaussSum: f32 = gaussCoeff.x;
    var color: vec4<f32> = textureSampleLevel(colorTexture, smp, colorTexCoord, 0.0) * gaussCoeff.x;
    gaussCoeff.x = gaussCoeff.x * gaussCoeff.y;
    gaussCoeff.y = gaussCoeff.y * gaussCoeff.z;

    // This is a common trick that lets us use the texture filtering hardware to evaluate two
    // texels at a time.
    // The basic principle is that, if c0 and c1 are colors of adjacent texels
    // and k0 and k1 are arbitrary factors, the formula `k0 * c0 + k1 * c1` is equivalent to
    // `(k0 + k1) * lerp(c0, c1, k1 / (k0 + k1))`.
    // Linear interpolation, as performed by the
    // texturing hardware when sampling adjacent pixels in one direction, evaluates
    // `lerp(c0, c1, t)` where t is the offset from the texel with color `c0`.
    // To evaluate the
    // formula `k0 * c0 + k1 * c1`, therefore, we can use the texture hardware to perform linear
    // interpolation with `t = k1 / (k0 + k1)`.
    for (var i: i32 = 1; i <= support; i += 2) {
        var gaussPartialSum: f32 = gaussCoeff.x;
        gaussCoeff.x = gaussCoeff.x * gaussCoeff.y;
        gaussCoeff.y = gaussCoeff.y * gaussCoeff.z;
        gaussPartialSum += gaussCoeff.x;

        let srcOffset: vec2<f32> = srcOffsetScale * (f32(i) + gaussCoeff.x / gaussPartialSum);
        color += (textureSampleLevel(colorTexture, smp, colorTexCoord - srcOffset, 0.0) +
                  textureSampleLevel(colorTexture, smp, colorTexCoord + srcOffset, 0.0)) * gaussPartialSum;
        gaussSum += 2.0 * gaussPartialSum;
        gaussCoeff.x = gaussCoeff.x * gaussCoeff.y;
        gaussCoeff.y = gaussCoeff.y * gaussCoeff.z;
    }

    // Finish.
    return color / gaussSum;
}

fn filterColorMatrix(
    colorTexCoord: vec2<f32>,
    colorTexture: texture_2d<f32>,
    filterParams0: vec4<f32>,
    filterParams1: vec4<f32>,
    filterParams2: vec4<f32>,
    filterParams3: vec4<f32>,
    filterParams4: vec4<f32>
) -> vec4<f32> {
    let srcColor: vec4<f32> = textureSampleLevel(colorTexture, smp, colorTexCoord, 0.0);
    let colorMatrix: mat4x4<f32> = mat4x4<f32>(filterParams0, filterParams1, filterParams2, filterParams3);
    return colorMatrix * srcColor + filterParams4;
}

fn filterNone(colorTexCoord: vec2<f32>, colorTexture: texture_2d<f32>) -> vec4<f32> {
    return textureSampleLevel(colorTexture, smp, colorTexCoord, 0.0);
}

fn filterColor(
    colorTexCoord: vec2<f32>,
    colorTexture: texture_2d<f32>,
    gammaLUT: texture_2d<f32>,
    colorTextureSize: vec2<f32>,
    fragCoord: vec2<f32>,
    framebufferSize: vec2<f32>,
    filterParams0: vec4<f32>,
    filterParams1: vec4<f32>,
    filterParams2: vec4<f32>,
    filterParams3: vec4<f32>,
    filterParams4: vec4<f32>,
    colorFilter: i32
) -> vec4<f32> {
    switch (colorFilter) {
        case 0x1: { // COMBINER_CTRL_FILTER_RADIAL_GRADIENT
            return filterRadialGradient(colorTexCoord, colorTexture, colorTextureSize, fragCoord, framebufferSize, filterParams0, filterParams1);
        }
        case 0x3: { // COMBINER_CTRL_FILTER_BLUR
            return filterBlur(colorTexCoord, colorTexture, colorTextureSize, filterParams0, filterParams1);
        }
        case 0x2: { // COMBINER_CTRL_FILTER_TEXT
            return filterText(colorTexCoord, colorTexture, gammaLUT, colorTextureSize, filterParams0, filterParams1, filterParams2);
        }
        case 0x4: { // COMBINER_CTRL_FILTER_COLOR_MATRIX
            return filterColorMatrix(colorTexCoord, colorTexture, filterParams0, filterParams1, filterParams2, filterParams3, filterParams4);
        }
        default: { break; }
    }
    return filterNone(colorTexCoord, colorTexture);
}

// Compositing
fn compositeSelect(cond: vec3<bool>, ifTrue: vec3<f32>, ifFalse: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        select(ifFalse.x, ifTrue.x, cond.x),
        select(ifFalse.y, ifTrue.y, cond.y),
        select(ifFalse.z, ifTrue.z, cond.z)
    );
}

fn compositeDivide(num: f32, denom: f32) -> f32 {
    return select(0.0, num / denom, denom != 0.0);
}

fn compositeColorDodge(destColor: vec3<f32>, srcColor: vec3<f32>) -> vec3<f32> {
    let destZero: vec3<bool> = destColor == vec3<f32>(0.0);
    let srcOne: vec3<bool> = srcColor == vec3<f32>(1.0);
    return compositeSelect(destZero, vec3<f32>(0.0),
           compositeSelect(srcOne, vec3<f32>(1.0), destColor / (vec3<f32>(1.0) - srcColor)));
}

// HSL to RGB alternative
fn compositeHSLToRGB(hsl: vec3<f32>) -> vec3<f32> {
    let a: f32 = hsl.y * min(hsl.z, 1.0 - hsl.z);
    let ks: vec3<f32> = (vec3<f32>(0.0, 8.0, 4.0) + vec3<f32>(hsl.x * FRAC_6_PI)) % 12.0;
    return vec3<f32>(hsl.z) - clamp(min(ks - vec3<f32>(3.0), vec3<f32>(9.0) - ks), vec3<f32>(-1.0), vec3<f32>(1.0)) * a;
}

// From RGB
fn compositeRGBToHSL(rgb: vec3<f32>) -> vec3<f32> {
    let v: f32 = max(max(rgb.r, rgb.g), rgb.b);
    let xMin: f32 = min(min(rgb.r, rgb.g), rgb.b);
    let c: f32 = v - xMin;
    let l: f32 = mix(xMin, v, 0.5);
    var terms: vec3<f32>;
    if (rgb.r == v) {
        terms = vec3<f32>(0.0, rgb.g, rgb.b);
    } else if (rgb.g == v) {
        terms = vec3<f32>(2.0, rgb.b, rgb.r);
    } else {
        terms = vec3<f32>(4.0, rgb.r, rgb.g);
    }
    let h: f32 = FRAC_PI_3 * compositeDivide(terms.x * c + terms.y - terms.z, c);
    let s: f32 = compositeDivide(c, v);
    return vec3<f32>(h, s, l);
}

fn compositeScreen(destColor: vec3<f32>, srcColor: vec3<f32>) -> vec3<f32> {
    return destColor + srcColor - destColor * srcColor;
}

fn compositeHardLight(destColor: vec3<f32>, srcColor: vec3<f32>) -> vec3<f32> {
    return compositeSelect(srcColor <= vec3<f32>(0.5),
           destColor * vec3<f32>(2.0) * srcColor,
           compositeScreen(destColor, vec3<f32>(2.0) * srcColor - vec3<f32>(1.0)));
}

fn compositeSoftLight(destColor: vec3<f32>, srcColor: vec3<f32>) -> vec3<f32> {
    let darkenedDestColor: vec3<f32> = compositeSelect(destColor <= vec3<f32>(0.25),
                           ((vec3<f32>(16.0) * destColor - vec3<f32>(12.0)) * destColor + vec3<f32>(4.0)) * destColor,
                           sqrt(destColor));
    let factor: vec3<f32> = compositeSelect(srcColor <= vec3<f32>(0.5),
                        destColor * (vec3<f32>(1.0) - destColor),
                        darkenedDestColor - destColor);
    return destColor + (srcColor * 2.0 - 1.0) * factor;
}

fn compositeHSL(destColor: vec3<f32>, srcColor: vec3<f32>, op: i32) -> vec3<f32> {
    switch (op) {
        case 0xc: { return vec3<f32>(srcColor.x, destColor.y, destColor.z); } // COMBINER_CTRL_COMPOSITE_HUE
        case 0xd: { return vec3<f32>(destColor.x, srcColor.y, destColor.z); } // COMBINER_CTRL_COMPOSITE_SATURATION
        case 0xe: { return vec3<f32>(srcColor.x, srcColor.y, destColor.z); } // COMBINER_CTRL_COMPOSITE_COLOR
        default:  { return vec3<f32>(destColor.x, destColor.y, srcColor.z); }
    }
}

fn compositeRGB(destColor: vec3<f32>, srcColor: vec3<f32>, op: i32) -> vec3<f32> {
    switch (op) {
        case 0x1: { return destColor * srcColor; } // COMBINER_CTRL_COMPOSITE_MULTIPLY
        case 0x2: { return compositeScreen(destColor, srcColor); } // COMBINER_CTRL_COMPOSITE_SCREEN
        case 0x3: { return compositeHardLight(srcColor, destColor); } // COMBINER_CTRL_COMPOSITE_OVERLAY
        case 0x4: { return min(destColor, srcColor); } // COMBINER_CTRL_COMPOSITE_DARKEN
        case 0x5: { return max(destColor, srcColor); } // COMBINER_CTRL_COMPOSITE_LIGHTEN
        case 0x6: { return compositeColorDodge(destColor, srcColor); } // COMBINER_CTRL_COMPOSITE_COLOR_DODGE
        case 0x7: { return vec3<f32>(1.0) - compositeColorDodge(vec3<f32>(1.0) - destColor, vec3<f32>(1.0) - srcColor); } // COMBINER_CTRL_COMPOSITE_COLOR_BURN
        case 0x8: { return compositeHardLight(destColor, srcColor); } // COMBINER_CTRL_COMPOSITE_HARD_LIGHT
        case 0x9: { return compositeSoftLight(destColor, srcColor); } // COMBINER_CTRL_COMPOSITE_SOFT_LIGHT
        case 0xa: { return abs(destColor - srcColor); } // COMBINER_CTRL_COMPOSITE_DIFFERENCE
        case 0xb: { return destColor + srcColor - vec3<f32>(2.0) * destColor * srcColor; } // COMBINER_CTRL_COMPOSITE_EXCLUSION
        case 0xc, 0xd, 0xe, 0xf: {
            return compositeHSLToRGB(compositeHSL(compositeRGBToHSL(destColor), compositeRGBToHSL(srcColor), op));
        }
        default: { break; }
    }
    return srcColor;
}

fn composite(srcColor: vec4<f32>, destTexture: texture_2d<f32>, destTextureSize: vec2<f32>, fragCoord: vec2<f32>, op: i32) -> vec4<f32> {
    if (op == COMBINER_CTRL_COMPOSITE_NORMAL) {
        return srcColor;
    }
    // FIXME(pcwalton): What should the output alpha be here?
    let destTexCoord: vec2<f32> = fragCoord / destTextureSize;
    let destColor: vec4<f32> = textureSampleLevel(destTexture, smp, destTexCoord, 0.0);
    let blendedRGB: vec3<f32> = compositeRGB(destColor.rgb, srcColor.rgb, op);
    return vec4<f32>(
        srcColor.a * (1.0 - destColor.a) * srcColor.rgb + srcColor.a * destColor.a * blendedRGB + (1.0 - srcColor.a) * destColor.rgb,
        1.0
    );
}

// Masks
fn sampleMask(maskAlpha: f32, maskTexture: texture_2d<f32>, maskTextureSize: vec2<f32>, maskTexCoord: vec3<f32>, maskCtrl: i32) -> f32 {
    if (maskCtrl == 0) { return maskAlpha; }
    let maskTexCoordI: vec2<i32> = vec2<i32>(floor(maskTexCoord.xy));
    let texel: vec4<f32> = textureSampleLevel(maskTexture, smp, (vec2<f32>(maskTexCoordI / vec2<i32>(1, 4)) + 0.5) / maskTextureSize, 0.0);
    var coverage: f32 = texel[maskTexCoordI.y % 4] + maskTexCoord.z;

    if ((maskCtrl & i32(TILE_CTRL_MASK_WINDING)) != 0) {
        coverage = abs(coverage);
    } else {
        coverage = 1.0 - abs(1.0 - (coverage % 2.0));
    }
    return min(maskAlpha, coverage);
}

// Main helper function
fn calculateColor(
    fragCoord: vec2<f32>,
    colorTexture0: texture_2d<f32>,
    maskTexture0: texture_2d<f32>,
    destTexture: texture_2d<f32>,
    gammaLUT: texture_2d<f32>,
    colorTextureSize0: vec2<f32>,
    maskTextureSize0: vec2<f32>,
    filterParams0: vec4<f32>,
    filterParams1: vec4<f32>,
    filterParams2: vec4<f32>,
    filterParams3: vec4<f32>,
    filterParams4: vec4<f32>,
    framebufferSize: vec2<f32>,
    ctrl: i32,
    maskTexCoord0: vec3<f32>,
    colorTexCoord0: vec2<f32>,
    baseColor: vec4<f32>,
    tileCtrl: i32
) -> vec4<f32> {
    // Sample mask.
    let maskCtrl0: i32 = (tileCtrl >> TILE_CTRL_MASK_0_SHIFT) & i32(TILE_CTRL_MASK_MASK);
    var maskAlpha: f32 = 1.0;
    maskAlpha = sampleMask(maskAlpha, maskTexture0, maskTextureSize0, maskTexCoord0, maskCtrl0);

    // Sample color.
    var color: vec4<f32> = baseColor;

    // Get color combine flag.
    let color0Combine: i32 = (ctrl >> COMBINER_CTRL_COLOR_COMBINE_SHIFT) & COMBINER_CTRL_COLOR_COMBINE_MASK;
    // Do combining.
    if (color0Combine != 0) {
        // Get color filter flag.
        let color0Filter: i32 = (ctrl >> COMBINER_CTRL_COLOR_FILTER_SHIFT) & COMBINER_CTRL_FILTER_MASK;

        // Do filtering.
        let color0: vec4<f32> = filterColor(
            colorTexCoord0, colorTexture0, gammaLUT, colorTextureSize0, fragCoord, framebufferSize,
            filterParams0, filterParams1, filterParams2, filterParams3, filterParams4, color0Filter
        );
        color = combineColor0(color, color0, color0Combine);
    }

    // Apply mask.
    color.a *= maskAlpha;

    // Apply composite.
    let compositeOp: i32 = (ctrl >> COMBINER_CTRL_COMPOSITE_SHIFT) & COMBINER_CTRL_COMPOSITE_MASK;
    color = composite(color, destTexture, framebufferSize, fragCoord, compositeOp);

    // Premultiply alpha.
    color.r *= color.a;
    color.g *= color.a;
    color.b *= color.a;
    return color;
}

fn fetchUnscaled(srcTexture: texture_2d<f32>, scale: vec2<f32>, originCoord: vec2<f32>, entry: i32) -> vec4<f32> {
    return textureSampleLevel(srcTexture, smp, (originCoord + vec2<f32>(0.5) + vec2<f32>(f32(entry), 0.0)) * scale, 0.0);
}

fn computeTileVaryings(
    position: vec2<f32>,
    colorEntry: i32,
    textureMetadata: texture_2d<f32>,
    textureMetadataSize: vec2<f32>,
    outColorTexCoord0: ptr<function, vec2<f32>>,
    outBaseColor: ptr<function, vec4<f32>>,
    outFilterParams0: ptr<function, vec4<f32>>,
    outFilterParams1: ptr<function, vec4<f32>>,
    outFilterParams2: ptr<function, vec4<f32>>,
    outFilterParams3: ptr<function, vec4<f32>>,
    outFilterParams4: ptr<function, vec4<f32>>,
    outCtrl: ptr<function, i32>
) {
    let metadataScale: vec2<f32> = vec2<f32>(1.0) / textureMetadataSize;
    let metadataEntryCoord: vec2<f32> = vec2<f32>(f32(colorEntry % 128 * 10), f32(colorEntry / 128));
    let colorTexMatrix0: vec4<f32> = fetchUnscaled(textureMetadata, metadataScale, metadataEntryCoord, 0);
    let colorTexOffsets: vec4<f32> = fetchUnscaled(textureMetadata, metadataScale, metadataEntryCoord, 1);
    let baseColor: vec4<f32>       = fetchUnscaled(textureMetadata, metadataScale, metadataEntryCoord, 2);
    let filterParams0: vec4<f32>   = fetchUnscaled(textureMetadata, metadataScale, metadataEntryCoord, 3);
    let filterParams1: vec4<f32>   = fetchUnscaled(textureMetadata, metadataScale, metadataEntryCoord, 4);
    let filterParams2: vec4<f32>   = fetchUnscaled(textureMetadata, metadataScale, metadataEntryCoord, 5);
    let filterParams3: vec4<f32>   = fetchUnscaled(textureMetadata, metadataScale, metadataEntryCoord, 6);
    let filterParams4: vec4<f32>   = fetchUnscaled(textureMetadata, metadataScale, metadataEntryCoord, 7);
    let extra: vec4<f32>           = fetchUnscaled(textureMetadata, metadataScale, metadataEntryCoord, 8);

    let matrix: mat2x2<f32> = mat2x2<f32>(colorTexMatrix0.xy, colorTexMatrix0.zw);
    *outColorTexCoord0 = matrix * position + colorTexOffsets.xy;
    *outBaseColor = baseColor;
    *outFilterParams0 = filterParams0;
    *outFilterParams1 = filterParams1;
    *outFilterParams2 = filterParams2;
    *outFilterParams3 = filterParams3;
    *outFilterParams4 = filterParams4;
    *outCtrl = i32(extra.x);
}

fn calculateTileIndex(bufferOffset: u32, tileRect: vec4<u32>, tileCoord: vec2<u32>) -> u32 {
    return bufferOffset + tileCoord.y * (tileRect.z - tileRect.x) + tileCoord.x;
}

fn toImageCoords(coords: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(coords.x, coords.y);
}

@compute @workgroup_size(16, 4)
fn cs_main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let tileCoord = vec2<i32>(i32(group_id.x), i32(group_id.y));
    let firstTileSubCoord = vec2<i32>(i32(local_id.x), i32(local_id.y)) * vec2<i32>(1, 4);
    let firstFragCoord = tileCoord * vec2<i32>(globals.uTileSize) + firstTileSubCoord;

    // Quick exit if this is guaranteed to be empty.
    var tileIndex: i32 = bFirstTileMap.data[u32(tileCoord.x + globals.uFramebufferTileSize.x * tileCoord.y)];

    if (tileIndex < 0 && globals.uLoadAction != LOAD_ACTION_CLEAR) { return; }

    var destColors: array<vec4<f32>, 4>;
    for (var subY: i32 = 0; subY < 4; subY++) {
        if (globals.uLoadAction == LOAD_ACTION_CLEAR) {
            destColors[subY] = globals.uClearColor;
        } else {
            // Not available for GLES.
            let imageCoords: vec2<i32> = toImageCoords(firstFragCoord + vec2<i32>(0, subY));
            destColors[subY] = textureLoad(uDestImage, imageCoords);
        }
    }

    while (tileIndex >= 0) {
        for (var subY: i32 = 0; subY < 4; subY++) {
            let tileSubCoord: vec2<i32> = firstTileSubCoord + vec2<i32>(0, subY);
            let fragCoord: vec2<f32> = vec2<f32>(firstFragCoord + vec2<i32>(0, subY)) + vec2<f32>(0.5);

            // [ +-8 | +-24 ] note that ALPHA_TILE_ID is signed.
            let rawAlphaData = bTiles.data[u32(tileIndex) * 4u + TILE_FIELD_BACKDROP_ALPHA_TILE_ID];
            let alphaTileIndex: i32 = (i32(rawAlphaData) << 8u) >> 8u; // 确保是 i32 类型的位移！
            let tileControlWord: u32 = bTiles.data[u32(tileIndex) * 4u + TILE_FIELD_CONTROL];
            let colorEntry: u32 = tileControlWord & 0xffffu;
            var tileCtrl: i32 = i32((tileControlWord >> 16u) & 0xffu);

            var backdrop: i32;
            var maskTileCoord: vec2<u32>;

            // alphaTileIndex >= 0 -> alpha tiles.
            // alphaTileIndex < 0 -> solid tiles.
            if (alphaTileIndex >= 0) {
                backdrop = 0;
                maskTileCoord = vec2<u32>(u32(alphaTileIndex) & 0xff, u32(alphaTileIndex) >> 8) * vec2<u32>(globals.uTileSize);

                // Uncomment this to hide alpha tiles.
                // return;
            } else {
                // We have no alpha mask.
                // Clear the mask bits so we don't try to look one up.
                backdrop = i32(tileControlWord) >> 24;

                // Handle solid tiles hiden by the even-odd fill rule.
                if (backdrop != 0) {
                    let maskCtrl: i32 = (tileCtrl >> TILE_CTRL_MASK_0_SHIFT) & i32(TILE_CTRL_MASK_MASK);
                    if ((maskCtrl & i32(TILE_CTRL_MASK_EVEN_ODD)) != 0 && (abs(backdrop) % 2) == 0) {
                        continue;
                    }
                }

                maskTileCoord = vec2<u32>(0u);
                tileCtrl &= ~i32(TILE_CTRL_MASK_MASK << TILE_CTRL_MASK_0_SHIFT);

                // Uncomment this to hide solid tiles.
                // return;
            }

            let maskTexCoord0: vec3<f32> = vec3<f32>(vec2<f32>(maskTileCoord) + vec2<f32>(tileSubCoord), f32(backdrop));
            var colorTexCoord0: vec2<f32>;
            var baseColor: vec4<f32>;
            var filterParams0: vec4<f32>;
            var filterParams1: vec4<f32>;
            var filterParams2: vec4<f32>;
            var filterParams3: vec4<f32>;
            var filterParams4: vec4<f32>;
            var ctrl: i32;

            computeTileVaryings(
                fragCoord, i32(colorEntry), uTextureMetadata, globals.uTextureMetadataSize,
                &colorTexCoord0, &baseColor, &filterParams0, &filterParams1, &filterParams2, &filterParams3, &filterParams4, &ctrl
            );

            // FIXME(pcwalton): The `uColorTexture0` below is a placeholder and needs to be replaced!
            // 此处一比一还原了原本被略过的外部全规格 calculateColor 函数参数集
            let srcColor: vec4<f32> = calculateColor(
                fragCoord, uColorTexture0, uMaskTexture0, uColorTexture0, uGammaLUT,
                globals.uColorTextureSize0, globals.uMaskTextureSize0,
                filterParams0, filterParams1, filterParams2, filterParams3, filterParams4,
                globals.uFramebufferSize, ctrl, maskTexCoord0, colorTexCoord0, baseColor, tileCtrl
            );

            destColors[subY] = destColors[subY] * (1.0 - srcColor.a) + srcColor;
        }

        tileIndex = i32(bTiles.data[u32(tileIndex) * 4u + TILE_FIELD_NEXT_TILE_ID]);
    }

    for (var subY: i32 = 0; subY < 4; subY++) {
        textureStore(uDestImage, toImageCoords(firstFragCoord + vec2<i32>(0, subY)), destColors[subY]);
    }
}
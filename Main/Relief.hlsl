// Compiled only for selected geometry passes. tex5 is reserved for untransformed
// positions on these variants. Eye.w == 0 in the tactical orthographic camera.
Texture2D<float4> s7Texture : register(t7);
SamplerState s7Sampler : register(s7);
uniform float4 u_relief[3]; // homogeneous eye, direction to sun, depth / clamp UV / tyre tracks

float heightAt(float2 uv, float lod) {
    return s7Texture.SampleLevel(s7Sampler, uv, lod).r;
}

// Convert a world direction to texture units along the surface. Derivatives
// preserve mirrored UV islands, non-square tiles and rotated terrain.
float2 reliefRay(float3 dir, float3 gu, float3 gv, float3 normal, float depth) {
    float2 slope = float2(dot(dir,gu),dot(dir,gv));
    return slope * (depth / max(0.28, dot(dir,normal)));
}

float3 parallax(float3 pos, float2 uv, float2 dx, float2 dy) {
    float3 px = ddx(pos), py = ddy(pos);
    float3 area = cross(px,py);
    float3 eye = u_relief[0].xyz - u_relief[0].w * pos;
    float area2 = dot(area,area);
    if (area2 < 1e-20 || dot(eye,eye) < 1e-16) return float3(uv,1);
    float3 view = normalize(eye);
    float3 normal = area * rsqrt(area2);
    normal *= dot(normal,view) < 0 ? -1 : 1;
    float3 gu = cross(dx.x * py - dy.x * px, area) / area2;
    float3 gv = cross(dx.y * py - dy.y * px, area) / area2;
    float g = length(gu);
    if (g < 1e-6 || length(gv) < 1e-6) return float3(uv,1);

    // In an orthographic view world distance does not measure magnification.
    // Fade as the projected footprint shrinks, and at grazing angles.
    float facing = dot(normal,view);
    float footprint = sqrt(sqrt(area2)) * g;
    float fade = (1 - smoothstep(0.0025,0.008,footprint)) * smoothstep(0.10,0.34,facing);
    float depth = u_relief[2].x / g;
    float2 ray = reliefRay(view,gu,gv,normal,depth);
    if (u_relief[2].y > 0) {
        float2 edge = min(uv,1-uv);
        float2 safe = smoothstep(0.0.xx,0.002 + abs(ray)*0.6,edge);
        fade *= safe.x * safe.y;
    }
    if (fade < 0.001) return float3(uv,1);

    uint width, height;
    s7Texture.GetDimensions(width,height);
    float2 res = float2(width,height);
    float lod = max(0.0, log2(max(length(dx*res),length(dy*res))));
    ray *= fade;
    int count = int(clamp(8.0 + length(ray*res)*0.75,8.0,28.0) + 0.5);
    float stepSize = 1.0 / float(count);
    const float plane = 128.0/255.0;
    float2 hit = uv + ray * (1.0-plane);
    float z = 1.0;
    float gap = z - heightAt(hit,lod);
    // Find the first crossing and refine within the last interval.
    [loop] for (int j=0; j<count; ++j) {
        float before = gap;
        z -= stepSize;
        hit -= ray * stepSize;
        gap = z - heightAt(hit,lod);
        if (gap <= 0.0) {
            float correction = stepSize * saturate(-gap / max(before-gap,1e-6));
            hit += ray * correction;
            break;
        }
    }

    float visibility = 1;
    float3 sun = u_relief[1].xyz;
    if (u_relief[2].z > 0 && dot(normal,sun) > 0.05) {
        // The original normal texture describes tread detail. Only relight
        // the wider slopes across the tyre channels, in the direct sun term.
        float2 tangent = float2(dot(gu,sun),dot(gv,sun)) / g;
        float radius = 0.013;
        float broad = max(lod,log2(max(1.0,0.008*res.x)));
        float h0 = heightAt(hit-radius*tangent,broad);
        float h1 = heightAt(hit+radius*tangent,broad);
        float slope = (h0-h1)*u_relief[2].x/(2*radius);
        float floorMask = smoothstep(0.035,0.23,plane - (h0+h1)*0.5);
        visibility += fade * (clamp(1.45*slope,-0.36,0.32) - 0.12*floorMask);
    }
    return float3(hit,visibility);
}

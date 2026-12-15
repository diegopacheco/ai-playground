import { MeshStandardMaterial } from "three";

export type Wiggle = { readonly material: MeshStandardMaterial; readonly time: { value: number } };

export function wiggleMaterial(threshold: number, amount: number, roughness = 0.4): Wiggle {
  const time = { value: 0 };
  const material = new MeshStandardMaterial({ vertexColors: true, roughness, metalness: 0.05 });
  material.onBeforeCompile = (shader) => {
    shader.uniforms["uTime"] = time;
    shader.vertexShader = "uniform float uTime;\n" + shader.vertexShader.replace(
      "#include <begin_vertex>",
      `#include <begin_vertex>
      float side = abs(position.x);
      if (side > ${threshold.toFixed(3)}) {
        float id = float(gl_InstanceID);
        float ph = uTime * 16.0 + id * 1.7 + (position.x > 0.0 ? 3.14159 : 0.0) + floor(position.z * 4.0) * 3.14159;
        float k = (side - ${threshold.toFixed(3)}) * ${amount.toFixed(3)};
        transformed.z += sin(ph) * k;
        transformed.y += max(0.0, cos(ph)) * k * 0.5;
      }`,
    );
  };
  return { material, time };
}

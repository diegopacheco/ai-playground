import * as THREE from "three";
import "./style.css";

const canvas = document.querySelector("#ocean-canvas");
const sceneWrap = document.querySelector("#scene-wrap");
const feedButton = document.querySelector("#feed-button");
const sleepButton = document.querySelector("#sleep-button");
const petButton = document.querySelector("#pet-button");
const swimButton = document.querySelector("#swim-button");
const shareButton = document.querySelector("#share-button");
const soundToggle = document.querySelector("#sound-toggle");
const seasonButton = document.querySelector("#season-button");
const seasonMenu = document.querySelector("#season-menu");
const seasonBadge = document.querySelector("#season-badge");
const sleepLabel = document.querySelector("#sleep-label");
const swimLabel = document.querySelector("#swim-label");
const shareLabel = document.querySelector("#share-label");
const costumeButton = document.querySelector("#costume-button");
const costumePanel = document.querySelector("#costume-panel");
const costumeClose = document.querySelector("#costume-close");
const speech = document.querySelector("#speech");
const achievement = document.querySelector("#achievement");
const weightValue = document.querySelector("#weight-value");
const heartLayer = document.querySelector("#heart-layer");
const confettiLayer = document.querySelector("#confetti-layer");
const dayNumber = document.querySelector("#day-number");

const ui = {
  food: {
    bar: document.querySelector("#food-bar"),
    value: document.querySelector("#food-value")
  },
  sleep: {
    bar: document.querySelector("#sleep-bar"),
    value: document.querySelector("#sleep-value")
  },
  happy: {
    bar: document.querySelector("#happy-bar"),
    value: document.querySelector("#happy-value")
  }
};

const state = {
  food: 78,
  sleep: 64,
  happy: 82,
  feeds: 0,
  sleeping: false,
  action: "idle",
  actionStarted: 0,
  swimDuration: 0,
  achievement: false,
  elapsedCare: 0,
  elapsedDay: 0,
  day: Number(localStorage.getItem("seagotchi-day") ?? 1),
  soundEnabled: localStorage.getItem("seagotchi-sound") !== "off",
  ambientEvent: null,
  ambientStarted: 0,
  ambientIndex: 0,
  sharing: false,
  shareKickStarted: 0,
  coat: localStorage.getItem("seagotchi-coat") ?? "brown",
  hat: localStorage.getItem("seagotchi-hat") ?? "none",
  season: localStorage.getItem("seagotchi-season") ?? (localStorage.getItem("seagotchi-xmas") === "on" ? "xmas" : "summer"),
  hatBeforeXmas: localStorage.getItem("seagotchi-hat-before-xmas") ?? "none",
  nextAmbientAt: performance.now() / 1000 + 12 + Math.random() * 8
};

const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: false,
  alpha: false,
  powerPreference: "high-performance"
});
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.BasicShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color("#7bd1df");
scene.fog = new THREE.Fog("#7bd1df", 13, 34);

const camera = new THREE.OrthographicCamera(-7, 7, 4.5, -4.5, 0.1, 60);
camera.position.set(9, 6.5, 12);
camera.lookAt(0, -0.15, 0);

scene.add(new THREE.HemisphereLight("#fff3c2", "#074f6d", 3.2));

const sunLight = new THREE.DirectionalLight("#fff1b0", 4.2);
sunLight.position.set(-5, 10, 7);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(1024, 1024);
sunLight.shadow.camera.left = -8;
sunLight.shadow.camera.right = 8;
sunLight.shadow.camera.top = 8;
sunLight.shadow.camera.bottom = -8;
scene.add(sunLight);

const colors = {
  rock: new THREE.MeshStandardMaterial({ color: "#675f5b", roughness: 1, flatShading: true }),
  rockLight: new THREE.MeshStandardMaterial({ color: "#8b7c70", roughness: 1, flatShading: true }),
  moss: new THREE.MeshStandardMaterial({ color: "#6f9c65", roughness: 1, flatShading: true }),
  fur: new THREE.MeshStandardMaterial({ color: "#6c4637", roughness: 0.92, flatShading: true }),
  furLight: new THREE.MeshStandardMaterial({ color: "#a7775e", roughness: 0.9, flatShading: true }),
  dark: new THREE.MeshStandardMaterial({ color: "#101923", roughness: 1, flatShading: true }),
  eye: new THREE.MeshStandardMaterial({ color: "#fff5cf", roughness: 1, flatShading: true }),
  flipper: new THREE.MeshStandardMaterial({ color: "#56352f", roughness: 1, flatShading: true }),
  fish: new THREE.MeshStandardMaterial({ color: "#f0bc49", roughness: 0.7, flatShading: true }),
  fishFin: new THREE.MeshStandardMaterial({ color: "#ff6b4e", roughness: 0.8, flatShading: true }),
  foam: new THREE.MeshBasicMaterial({ color: "#e2fff3" }),
  poop: new THREE.MeshStandardMaterial({ color: "#493126", roughness: 1, flatShading: true }),
  stink: new THREE.MeshStandardMaterial({
    color: "#a7d65d",
    roughness: 1,
    flatShading: true,
    transparent: true,
    opacity: 0.72
  })
};

const createCoatMaterial = (color) => new THREE.MeshStandardMaterial({
  color,
  roughness: 0.68
});

const cuteMaterials = {
  eyeWhite: new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.25 }),
  pupil: new THREE.MeshStandardMaterial({ color: "#0b1018", roughness: 0.15 }),
  glint: new THREE.MeshBasicMaterial({ color: "#ffffff" }),
  blush: new THREE.MeshBasicMaterial({ color: "#ff8fa8", transparent: true, opacity: 0.75 }),
  nose: new THREE.MeshStandardMaterial({ color: "#1d1416", roughness: 0.2 })
};

const coatMaterials = {
  brown: {
    fur: createCoatMaterial("#6c4637"),
    light: createCoatMaterial("#a7775e"),
    flipper: createCoatMaterial("#56352f")
  },
  gray: {
    fur: createCoatMaterial("#737d79"),
    light: createCoatMaterial("#b9ae98"),
    flipper: createCoatMaterial("#505b58")
  },
  white: {
    fur: createCoatMaterial("#d9d2c0"),
    light: createCoatMaterial("#f2dfb9"),
    flipper: createCoatMaterial("#aaa696")
  }
};

const makeMesh = (geometry, material, position, scale, rotation) => {
  const item = new THREE.Mesh(geometry, material);
  item.position.set(...position);
  item.scale.set(...scale);
  item.rotation.set(...rotation);
  item.castShadow = true;
  item.receiveShadow = true;
  return item;
};

const world = new THREE.Group();
scene.add(world);

const oceanGeometry = new THREE.PlaneGeometry(44, 32, 54, 42);
const oceanMaterial = new THREE.ShaderMaterial({
  uniforms: {
    time: { value: 0 },
    deepColor: { value: new THREE.Color("#06496d") },
    lightColor: { value: new THREE.Color("#18a6ba") },
    foamColor: { value: new THREE.Color("#d8f7de") }
  },
  vertexShader: `
    uniform float time;
    varying float waveHeight;
    varying vec2 waterUv;
    void main() {
      vec3 point = position;
      float waveA = sin(point.x * 0.72 + time * 1.65) * 0.24;
      float waveB = sin(point.y * 1.08 - time * 1.15) * 0.14;
      float waveC = sin((point.x + point.y) * 1.6 + time * 0.85) * 0.06;
      point.z += waveA + waveB + waveC;
      waveHeight = point.z;
      waterUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(point, 1.0);
    }
  `,
  fragmentShader: `
    uniform vec3 deepColor;
    uniform vec3 lightColor;
    uniform vec3 foamColor;
    varying float waveHeight;
    varying vec2 waterUv;
    void main() {
      float band = floor((waveHeight + 0.45) * 8.0) / 8.0;
      float shimmer = step(0.93, sin(waterUv.x * 220.0 + waterUv.y * 80.0));
      vec3 color = mix(deepColor, lightColor, clamp(band + 0.35, 0.0, 1.0));
      color = mix(color, foamColor, shimmer * step(0.12, waveHeight) * 0.42);
      gl_FragColor = vec4(color, 1.0);
    }
  `
});
const ocean = new THREE.Mesh(oceanGeometry, oceanMaterial);
ocean.rotation.x = -Math.PI / 2;
ocean.position.y = -1.12;
ocean.receiveShadow = true;
world.add(ocean);

const sun = makeMesh(
  new THREE.CircleGeometry(2.1, 16),
  new THREE.MeshBasicMaterial({ color: "#ffd25a" }),
  [-5.7, 4.4, -10],
  [1, 1, 1],
  [0, 0, 0]
);
world.add(sun);

const distantRockMaterial = new THREE.MeshStandardMaterial({
  color: "#406a6c",
  roughness: 1,
  flatShading: true
});

for (let index = 0; index < 7; index += 1) {
  const distantRock = makeMesh(
    new THREE.DodecahedronGeometry(1, 0),
    distantRockMaterial,
    [-10 + index * 3.7, -0.65, -8.5 - (index % 2) * 1.2],
    [2.3, 0.5 + (index % 3) * 0.15, 1.2],
    [0, index * 0.3, 0]
  );
  distantRock.castShadow = false;
  world.add(distantRock);
}

const rockGroup = new THREE.Group();
rockGroup.position.set(0, -0.42, 0);
world.add(rockGroup);

const rock = makeMesh(
  new THREE.DodecahedronGeometry(2.25, 1),
  colors.rock,
  [0, 0, 0],
  [1.8, 0.48, 1.2],
  [0, 0.2, -0.03]
);
rockGroup.add(rock);

const rockTop = makeMesh(
  new THREE.DodecahedronGeometry(1.85, 1),
  colors.rockLight,
  [-0.25, 0.48, 0.04],
  [1.75, 0.24, 1.03],
  [0, -0.13, 0]
);
rockGroup.add(rockTop);

for (let index = 0; index < 6; index += 1) {
  const moss = makeMesh(
    new THREE.IcosahedronGeometry(0.42, 0),
    colors.moss,
    [-2.8 + index * 1.08, 0.65 + (index % 2) * 0.05, 0.6 - (index % 3) * 0.35],
    [1.3, 0.12, 0.65],
    [0, index * 0.8, 0]
  );
  moss.castShadow = false;
  rockGroup.add(moss);
}

const sealRoot = new THREE.Group();
sealRoot.position.set(-0.15, 0.56, 0.2);
sealRoot.rotation.y = -0.2;
world.add(sealRoot);

const sealRestPosition = new THREE.Vector3(-0.15, 0.56, 0.2);
const sealSwimCenter = new THREE.Vector3(3.45, -1.05, 4.6);
const sealSwimRight = new THREE.Vector3(0.8, 0, -0.6);

const sealMorph = new THREE.Group();
sealRoot.add(sealMorph);

const body = makeMesh(
  new THREE.SphereGeometry(1, 32, 22),
  colors.fur,
  [-0.35, 0.35, 0],
  [1.65, 0.72, 0.72],
  [0, 0, -0.08]
);
sealMorph.add(body);

const belly = makeMesh(
  new THREE.SphereGeometry(1, 28, 18),
  colors.furLight,
  [0.05, 0.12, 0.54],
  [0.85, 0.45, 0.18],
  [0, 0, -0.12]
);
sealMorph.add(belly);

const neck = makeMesh(
  new THREE.CylinderGeometry(0.54, 0.82, 1.12, 24),
  colors.fur,
  [0.85, 0.76, 0],
  [1, 1, 1],
  [0, 0, -0.72]
);
sealMorph.add(neck);

const headPivot = new THREE.Group();
headPivot.position.set(1.22, 1.02, 0);
sealMorph.add(headPivot);

const head = makeMesh(
  new THREE.SphereGeometry(0.64, 32, 22),
  colors.fur,
  [0, 0, 0],
  [1.02, 0.9, 0.92],
  [0, 0, -0.05]
);
headPivot.add(head);

const muzzle = makeMesh(
  new THREE.SphereGeometry(0.34, 24, 16),
  colors.furLight,
  [0.47, -0.12, 0.28],
  [1, 0.72, 0.75],
  [0, 0, 0]
);
headPivot.add(muzzle);

const nose = makeMesh(
  new THREE.SphereGeometry(0.13, 18, 12),
  cuteMaterials.nose,
  [0.76, -0.06, 0.35],
  [1.1, 0.8, 0.8],
  [0, 0, 0]
);
headPivot.add(nose);

const mouthInterior = makeMesh(
  new THREE.SphereGeometry(0.22, 18, 12),
  colors.dark,
  [0.57, -0.24, 0.31],
  [1.05, 0.28, 0.7],
  [0, 0, 0]
);
headPivot.add(mouthInterior);

const jawPivot = new THREE.Group();
jawPivot.position.set(0.4, -0.2, 0.28);
headPivot.add(jawPivot);

const lowerJaw = makeMesh(
  new THREE.SphereGeometry(0.25, 18, 12),
  colors.furLight,
  [0.16, -0.08, 0.03],
  [1.05, 0.38, 0.72],
  [0, 0, 0]
);
jawPivot.add(lowerJaw);

const faceGroup = new THREE.Group();
faceGroup.rotation.set(-0.22, 0.68, -0.04);
headPivot.add(faceGroup);

const createEye = (x) => {
  const eye = new THREE.Group();
  eye.position.set(x, 0.17, 0.59);
  const white = makeMesh(
    new THREE.SphereGeometry(0.155, 20, 14),
    cuteMaterials.eyeWhite,
    [0, 0, 0],
    [1, 1.08, 0.45],
    [0, 0, 0]
  );
  const pupil = makeMesh(
    new THREE.SphereGeometry(0.108, 20, 14),
    cuteMaterials.pupil,
    [0, -0.02, 0.05],
    [1, 1.1, 0.5],
    [0, 0, 0]
  );
  const glint = new THREE.Group();
  glint.add(
    makeMesh(new THREE.SphereGeometry(0.036, 10, 8), cuteMaterials.glint, [0.035, 0.04, 0.1], [1, 1, 0.5], [0, 0, 0]),
    makeMesh(new THREE.SphereGeometry(0.017, 8, 6), cuteMaterials.glint, [-0.035, -0.045, 0.1], [1, 1, 0.5], [0, 0, 0])
  );
  eye.add(white, pupil, glint);
  faceGroup.add(eye);
  return { eye, glint };
};

const leftEyeParts = createEye(-0.18);
const rightEyeParts = createEye(0.18);

[-0.36, 0.36].forEach((x) => {
  const cheek = makeMesh(
    new THREE.SphereGeometry(0.085, 16, 10),
    cuteMaterials.blush,
    [x, -0.04, 0.54],
    [1.35, 0.72, 0.3],
    [0, 0, 0]
  );
  cheek.castShadow = false;
  faceGroup.add(cheek);
});
const leftEye = leftEyeParts.eye;
const farEye = rightEyeParts.eye;
const eyeGlint = leftEyeParts.glint;
const farEyeGlint = rightEyeParts.glint;

const ear = makeMesh(
  new THREE.SphereGeometry(0.12, 14, 10),
  colors.flipper,
  [-0.42, 0.16, 0.36],
  [0.45, 0.9, 0.35],
  [0, 0, 0.4]
);
headPivot.add(ear);

const makeWhisker = (start, end) => {
  const direction = new THREE.Vector3().subVectors(end, start);
  const midpoint = new THREE.Vector3().addVectors(start, end).multiplyScalar(0.5);
  const whisker = makeMesh(
    new THREE.CylinderGeometry(0.008, 0.008, direction.length(), 4),
    colors.eye,
    [midpoint.x, midpoint.y, midpoint.z],
    [1, 1, 1],
    [0, 0, 0]
  );
  whisker.quaternion.setFromUnitVectors(
    new THREE.Vector3(0, 1, 0),
    direction.normalize()
  );
  whisker.castShadow = false;
  return whisker;
};

faceGroup.add(makeWhisker(new THREE.Vector3(-0.18, -0.13, 0.61), new THREE.Vector3(-0.82, -0.02, 0.64)));
faceGroup.add(makeWhisker(new THREE.Vector3(-0.2, -0.18, 0.61), new THREE.Vector3(-0.88, -0.2, 0.64)));
faceGroup.add(makeWhisker(new THREE.Vector3(-0.18, -0.23, 0.61), new THREE.Vector3(-0.8, -0.38, 0.64)));
faceGroup.add(makeWhisker(new THREE.Vector3(0.18, -0.13, 0.61), new THREE.Vector3(0.82, -0.02, 0.64)));
faceGroup.add(makeWhisker(new THREE.Vector3(0.2, -0.18, 0.61), new THREE.Vector3(0.88, -0.2, 0.64)));
faceGroup.add(makeWhisker(new THREE.Vector3(0.18, -0.23, 0.61), new THREE.Vector3(0.8, -0.38, 0.64)));

const frontFlipper = makeMesh(
  new THREE.CapsuleGeometry(0.2, 0.88, 8, 16),
  colors.flipper,
  [0.32, -0.04, 0.6],
  [1, 1, 0.55],
  [0.15, 0, 1.02]
);
sealMorph.add(frontFlipper);

const farFlipper = makeMesh(
  new THREE.CapsuleGeometry(0.18, 0.72, 8, 16),
  colors.flipper,
  [0.18, 0, -0.55],
  [1, 1, 0.5],
  [-0.2, 0, -0.92]
);
sealMorph.add(farFlipper);

const tailLeft = makeMesh(
  new THREE.CapsuleGeometry(0.25, 0.75, 3, 6),
  colors.flipper,
  [-1.75, 0.28, 0.19],
  [1, 1, 0.5],
  [0, 0.25, 1.15]
);
sealMorph.add(tailLeft);

const tailRight = makeMesh(
  new THREE.CapsuleGeometry(0.25, 0.75, 3, 6),
  colors.flipper,
  [-1.75, 0.28, -0.19],
  [1, 1, 0.5],
  [0, -0.25, 1.15]
);
sealMorph.add(tailRight);

const goldMaterial = new THREE.MeshStandardMaterial({ color: "#f6c945", roughness: 0.45, metalness: 0.38, flatShading: true });
const blueHatMaterial = new THREE.MeshStandardMaterial({ color: "#165984", roughness: 0.92, flatShading: true });
const blueHatLightMaterial = new THREE.MeshStandardMaterial({ color: "#49b9cf", roughness: 0.88, flatShading: true });
const vikingMaterial = new THREE.MeshStandardMaterial({ color: "#798892", roughness: 0.72, metalness: 0.18, flatShading: true });
const hornMaterial = new THREE.MeshStandardMaterial({ color: "#fff0c7", roughness: 0.9, flatShading: true });
const blondeMaterial = new THREE.MeshStandardMaterial({ color: "#f3d45b", roughness: 0.9, flatShading: true });

const crownHat = new THREE.Group();
crownHat.position.set(0, 0.58, 0);
crownHat.add(makeMesh(new THREE.CylinderGeometry(0.34, 0.39, 0.18, 8), goldMaterial, [0, 0.08, 0], [1, 1, 1], [0, 0, 0]));
[-0.25, 0, 0.25].forEach((x, index) => {
  crownHat.add(makeMesh(new THREE.ConeGeometry(0.13, index === 1 ? 0.48 : 0.38, 4), goldMaterial, [x, index === 1 ? 0.38 : 0.33, 0], [1, 1, 1], [0, 0, 0]));
});

const blueHat = new THREE.Group();
blueHat.position.set(0, 0.51, 0);
blueHat.add(
  makeMesh(new THREE.SphereGeometry(0.43, 10, 6, 0, Math.PI * 2, 0, Math.PI / 2), blueHatMaterial, [0, 0.02, 0], [1, 0.86, 0.94], [0, 0, 0]),
  makeMesh(new THREE.CylinderGeometry(0.43, 0.43, 0.13, 10), blueHatLightMaterial, [0, 0.01, 0], [1, 1, 0.94], [0, 0, 0]),
  makeMesh(new THREE.IcosahedronGeometry(0.13, 1), blueHatLightMaterial, [0, 0.43, 0], [1, 1, 1], [0, 0, 0])
);

const vikingHat = new THREE.Group();
vikingHat.position.set(0, 0.49, 0);
vikingHat.add(
  makeMesh(new THREE.SphereGeometry(0.43, 9, 5, 0, Math.PI * 2, 0, Math.PI / 2), vikingMaterial, [0, 0, 0], [1, 0.84, 0.95], [0, 0, 0]),
  makeMesh(new THREE.ConeGeometry(0.13, 0.55, 7), hornMaterial, [-0.48, 0.28, 0], [1, 1, 1], [0, 0, 1.05]),
  makeMesh(new THREE.ConeGeometry(0.13, 0.55, 7), hornMaterial, [0.48, 0.28, 0], [1, 1, 1], [0, 0, -1.05])
);

const blondeWig = new THREE.Group();
blondeWig.position.set(0, 0.42, 0);
[
  [-0.38, -0.02, 0.02, 0.26],
  [-0.2, 0.17, 0, 0.28],
  [0.04, 0.24, 0, 0.31],
  [0.29, 0.13, 0, 0.27],
  [0.43, -0.05, 0, 0.23],
  [-0.31, -0.22, 0.01, 0.22],
  [0.34, -0.23, 0.01, 0.21]
].forEach(([x, y, z, scale]) => {
  blondeWig.add(makeMesh(new THREE.IcosahedronGeometry(1, 1), blondeMaterial, [x, y, z], [scale, scale * 1.15, scale], [0, 0, 0]));
});

const hatMat = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.6, ...extra });
const whiteHatMaterial = hatMat("#fdfbf4");
const blackHatMaterial = hatMat("#1b1c22");
const redHatMaterial = hatMat("#d8243a");
const duckMaterial = hatMat("#ffd93b");
const beakMaterial = hatMat("#ff8a1f");

const partyHat = new THREE.Group();
partyHat.position.set(0.04, 0.5, 0);
partyHat.rotation.z = -0.18;
partyHat.add(makeMesh(new THREE.ConeGeometry(0.27, 0.74, 24), hatMat("#ff5fa2"), [0, 0.37, 0], [1, 1, 1], [0, 0, 0]));
[0.16, 0.38, 0.58].forEach((y, index) => {
  const radius = 0.27 * (1 - y / 0.74) + 0.012;
  partyHat.add(makeMesh(new THREE.TorusGeometry(radius, 0.022, 8, 24), hatMat(index % 2 ? "#4fd6ff" : "#ffe14d"), [0, y, 0], [1, 1, 1], [Math.PI / 2, 0, 0]));
});
partyHat.add(makeMesh(new THREE.IcosahedronGeometry(0.1, 2), hatMat("#ffe14d"), [0, 0.78, 0], [1, 1, 1], [0, 0, 0]));

const chefHat = new THREE.Group();
chefHat.position.set(0, 0.5, 0);
chefHat.add(makeMesh(new THREE.CylinderGeometry(0.33, 0.36, 0.34, 24), whiteHatMaterial, [0, 0.14, 0], [1, 1, 1], [0, 0, 0]));
[[0, 0.48, 0, 0.3], [-0.2, 0.42, 0.12, 0.2], [0.2, 0.42, -0.12, 0.2], [0.18, 0.44, 0.16, 0.19], [-0.18, 0.44, -0.16, 0.19]].forEach(([x, y, z, r]) => {
  chefHat.add(makeMesh(new THREE.SphereGeometry(r, 18, 12), whiteHatMaterial, [x, y, z], [1, 0.85, 1], [0, 0, 0]));
});

const propellerBlades = new THREE.Group();
propellerBlades.position.set(0, 0.56, 0);
propellerBlades.add(
  makeMesh(new THREE.BoxGeometry(0.72, 0.025, 0.12), hatMat("#ff4d4d"), [0, 0, 0], [1, 1, 1], [0, 0, 0.12]),
  makeMesh(new THREE.BoxGeometry(0.12, 0.025, 0.72), hatMat("#3d7bff"), [0, 0, 0], [1, 1, 1], [0.12, 0, 0])
);
const propellerHat = new THREE.Group();
propellerHat.position.set(0, 0.48, 0);
["#ff4d4d", "#ffd23d", "#3d7bff", "#41d17a"].forEach((color, index) => {
  propellerHat.add(makeMesh(new THREE.SphereGeometry(0.42, 12, 8, index * Math.PI / 2, Math.PI / 2, 0, Math.PI / 2), hatMat(color), [0, 0, 0], [1, 0.8, 1], [0, 0, 0]));
});
propellerHat.add(
  makeMesh(new THREE.CylinderGeometry(0.025, 0.025, 0.22, 8), hatMat("#d9dde3", { metalness: 0.5 }), [0, 0.44, 0], [1, 1, 1], [0, 0, 0]),
  propellerBlades
);

const pirateHat = new THREE.Group();
pirateHat.position.set(0, 0.5, 0);
pirateHat.rotation.y = 0.68;
pirateHat.add(
  makeMesh(new THREE.CylinderGeometry(0.58, 0.58, 0.14, 32, 1, false, Math.PI / 2, Math.PI), blackHatMaterial, [0, 0, 0], [1, 1, 1], [Math.PI / 2, 0, 0]),
  makeMesh(new THREE.TorusGeometry(0.58, 0.025, 8, 32, Math.PI), goldMaterial, [0, 0, 0.08], [1, 1, 1], [0, 0, 0]),
  makeMesh(new THREE.SphereGeometry(0.1, 16, 12), whiteHatMaterial, [0, 0.27, 0.08], [1, 0.9, 0.5], [0, 0, 0]),
  makeMesh(new THREE.BoxGeometry(0.3, 0.04, 0.03), whiteHatMaterial, [0, 0.13, 0.08], [1, 1, 1], [0, 0, 0.6]),
  makeMesh(new THREE.BoxGeometry(0.3, 0.04, 0.03), whiteHatMaterial, [0, 0.13, 0.08], [1, 1, 1], [0, 0, -0.6])
);

const cowboyHat = new THREE.Group();
cowboyHat.position.set(0, 0.48, 0);
cowboyHat.rotation.z = 0.12;
const cowboyMaterial = hatMat("#a8662f");
cowboyHat.add(
  makeMesh(new THREE.CylinderGeometry(0.72, 0.72, 0.05, 32), cowboyMaterial, [0, 0.02, 0], [1, 1, 0.82], [0, 0, 0]),
  makeMesh(new THREE.CylinderGeometry(0.3, 0.37, 0.36, 24), cowboyMaterial, [0, 0.2, 0], [1, 1, 0.9], [0, 0, 0]),
  makeMesh(new THREE.CylinderGeometry(0.375, 0.375, 0.07, 24), hatMat("#3a2416"), [0, 0.08, 0], [1, 1, 0.9], [0, 0, 0]),
  makeMesh(new THREE.TorusGeometry(0.72, 0.04, 8, 32), cowboyMaterial, [0, 0.06, 0], [1, 0.82, 1], [Math.PI / 2, 0, 0])
);

const duckHat = new THREE.Group();
duckHat.position.set(0, 0.5, 0);
duckHat.rotation.y = 0.68;
duckHat.add(
  makeMesh(new THREE.SphereGeometry(0.3, 20, 14), duckMaterial, [0, 0.16, -0.04], [1, 0.75, 1.2], [0, 0, 0]),
  makeMesh(new THREE.SphereGeometry(0.19, 20, 14), duckMaterial, [0, 0.45, 0.14], [1, 1, 1], [0, 0, 0]),
  makeMesh(new THREE.SphereGeometry(0.09, 14, 10), beakMaterial, [0, 0.42, 0.33], [1.2, 0.45, 1], [0, 0, 0]),
  makeMesh(new THREE.ConeGeometry(0.1, 0.18, 10), duckMaterial, [0, 0.26, -0.36], [1, 1, 1], [-1.1, 0, 0]),
  makeMesh(new THREE.SphereGeometry(0.035, 10, 8), cuteMaterials.pupil, [-0.09, 0.5, 0.28], [1, 1, 1], [0, 0, 0]),
  makeMesh(new THREE.SphereGeometry(0.035, 10, 8), cuteMaterials.pupil, [0.09, 0.5, 0.28], [1, 1, 1], [0, 0, 0])
);

const santaHat = new THREE.Group();
santaHat.position.set(0, 0.5, 0);
santaHat.add(
  makeMesh(new THREE.TorusGeometry(0.4, 0.09, 12, 32), whiteHatMaterial, [0, 0.02, 0], [1, 1, 1], [Math.PI / 2, 0, 0]),
  makeMesh(new THREE.ConeGeometry(0.38, 0.6, 28, 1, true), redHatMaterial, [0, 0.3, 0], [1, 1, 1], [0, 0, 0])
);
const santaTip = new THREE.Group();
santaTip.position.set(0, 0.56, 0);
santaTip.rotation.z = -0.95;
santaTip.add(
  makeMesh(new THREE.ConeGeometry(0.15, 0.42, 20), redHatMaterial, [0, 0.18, 0], [1, 1, 1], [0, 0, 0]),
  makeMesh(new THREE.IcosahedronGeometry(0.11, 2), whiteHatMaterial, [0, 0.42, 0], [1, 1, 1], [0, 0, 0])
);
santaHat.add(santaTip);

const topHat = new THREE.Group();
topHat.position.set(0, 0.48, 0);
topHat.rotation.z = -0.1;
topHat.add(
  makeMesh(new THREE.CylinderGeometry(0.5, 0.5, 0.04, 28), blackHatMaterial, [0, 0.02, 0], [1, 1, 0.9], [0, 0, 0]),
  makeMesh(new THREE.CylinderGeometry(0.29, 0.3, 0.52, 24), blackHatMaterial, [0, 0.28, 0], [1, 1, 0.9], [0, 0, 0]),
  makeMesh(new THREE.CylinderGeometry(0.305, 0.305, 0.09, 24), redHatMaterial, [0, 0.1, 0], [1, 1, 0.9], [0, 0, 0])
);

const wizardMaterial = hatMat("#6a3fd1");
const starMaterial = new THREE.MeshBasicMaterial({ color: "#ffe14d" });
const wizardHat = new THREE.Group();
wizardHat.position.set(0, 0.48, 0);
wizardHat.rotation.z = 0.14;
wizardHat.add(
  makeMesh(new THREE.CylinderGeometry(0.56, 0.56, 0.04, 28), hatMat("#4b2a9e"), [0, 0.02, 0], [1, 1, 0.9], [0, 0, 0]),
  makeMesh(new THREE.ConeGeometry(0.34, 0.95, 24), wizardMaterial, [0, 0.5, 0], [1, 1, 1], [0, 0, 0])
);
[[0.1, 0.32, 0.25, 0.07], [-0.12, 0.55, 0.18, 0.055], [0.05, 0.76, 0.1, 0.045]].forEach(([x, y, z, size]) => {
  wizardHat.add(makeMesh(new THREE.OctahedronGeometry(size, 0), starMaterial, [x, y, z], [1, 1, 0.4], [0, 0, 0]));
});

const flowerCrown = new THREE.Group();
flowerCrown.position.set(0, 0.44, 0);
flowerCrown.add(makeMesh(new THREE.TorusGeometry(0.38, 0.035, 8, 32), hatMat("#4f9a3a"), [0, 0, 0], [1, 1, 1], [Math.PI / 2, 0, 0]));
["#ff7eb6", "#ffd23d", "#b58cff", "#ff9e6b", "#fdfbf4", "#ff7eb6", "#ffd23d", "#b58cff"].forEach((color, index) => {
  const angle = (index / 8) * Math.PI * 2;
  const x = Math.cos(angle) * 0.38;
  const z = Math.sin(angle) * 0.38;
  flowerCrown.add(
    makeMesh(new THREE.SphereGeometry(0.1, 12, 8), hatMat(color), [x, 0.03, z], [1, 0.6, 1], [0, 0, 0]),
    makeMesh(new THREE.SphereGeometry(0.045, 10, 8), hatMat("#ffd23d"), [x, 0.08, z], [1, 1, 1], [0, 0, 0])
  );
});

const bunnyEars = new THREE.Group();
bunnyEars.position.set(0, 0.42, 0);
bunnyEars.add(makeMesh(new THREE.TorusGeometry(0.36, 0.035, 8, 24, Math.PI), hatMat("#ff7eb6"), [0, 0, 0], [1, 1, 1], [0, 0, 0]));
[-1, 1].forEach((side) => {
  bunnyEars.add(
    makeMesh(new THREE.SphereGeometry(1, 16, 12), whiteHatMaterial, [side * 0.19, 0.55, 0], [0.14, 0.48, 0.08], [0, 0, side * -0.22]),
    makeMesh(new THREE.SphereGeometry(1, 16, 12), hatMat("#ffa8c8"), [side * 0.19, 0.55, 0.05], [0.075, 0.36, 0.04], [0, 0, side * -0.22])
  );
});

const hats = {
  none: null,
  crown: crownHat,
  blue: blueHat,
  viking: vikingHat,
  wig: blondeWig,
  party: partyHat,
  chef: chefHat,
  propeller: propellerHat,
  pirate: pirateHat,
  cowboy: cowboyHat,
  duck: duckHat,
  santa: santaHat,
  top: topHat,
  wizard: wizardHat,
  flower: flowerCrown,
  bunny: bunnyEars
};

Object.values(hats).forEach((hat) => {
  if (!hat) return;
  hat.visible = false;
  headPivot.add(hat);
});

const fishGroup = new THREE.Group();
fishGroup.visible = false;
world.add(fishGroup);
const fishStart = new THREE.Vector3(4.6, 1.55, 1.1);
const fishTarget = new THREE.Vector3();

const fishBody = makeMesh(
  new THREE.SphereGeometry(0.28, 7, 5),
  colors.fish,
  [0, 0, 0],
  [1.4, 0.72, 0.45],
  [0, 0, 0]
);
fishGroup.add(fishBody);

const fishTail = makeMesh(
  new THREE.ConeGeometry(0.32, 0.5, 3),
  colors.fishFin,
  [-0.58, 0, 0],
  [1, 1, 0.5],
  [0, 0, -Math.PI / 2]
);
fishGroup.add(fishTail);

const fishEye = makeMesh(
  new THREE.SphereGeometry(0.04, 4, 3),
  colors.dark,
  [0.26, 0.12, 0.13],
  [1, 1, 0.6],
  [0, 0, 0]
);
fishGroup.add(fishEye);

const swimmers = [];

const createSwimmer = (index) => {
  const swimmer = new THREE.Group();
  const swimmerMaterial = index % 2 ? colors.fur : colors.furLight;
  const swimmerBody = makeMesh(
    new THREE.SphereGeometry(0.52, 8, 6),
    swimmerMaterial,
    [0, 0, 0],
    [1.75, 0.58, 0.62],
    [0, 0, 0]
  );
  const swimmerNeck = makeMesh(
    new THREE.CylinderGeometry(0.3, 0.46, 0.72, 7),
    swimmerMaterial,
    [0.57, 0.22, 0],
    [1, 1, 1],
    [0, 0, -0.78]
  );
  const swimmerHead = makeMesh(
    new THREE.SphereGeometry(0.36, 8, 6),
    swimmerMaterial,
    [0.82, 0.38, 0],
    [1, 0.9, 0.9],
    [0, 0, 0]
  );
  const swimmerMuzzle = makeMesh(
    new THREE.SphereGeometry(0.16, 6, 4),
    colors.furLight,
    [1.1, 0.3, 0.15],
    [1, 0.7, 0.75],
    [0, 0, 0]
  );
  const swimmerNose = makeMesh(
    new THREE.SphereGeometry(0.07, 5, 3),
    colors.dark,
    [1.23, 0.31, 0.19],
    [1, 0.75, 0.65],
    [0, 0, 0]
  );
  const swimmerEyeLeft = makeMesh(
    new THREE.SphereGeometry(0.045, 5, 3),
    colors.dark,
    [0.94, 0.48, 0.27],
    [1, 1, 0.5],
    [0, 0, 0]
  );
  const swimmerEyeRight = makeMesh(
    new THREE.SphereGeometry(0.045, 5, 3),
    colors.dark,
    [1.08, 0.45, 0.23],
    [1, 1, 0.5],
    [0, 0, 0]
  );
  const swimmerFlipper = makeMesh(
    new THREE.CapsuleGeometry(0.13, 0.54, 2, 5),
    colors.flipper,
    [0.1, -0.18, 0.5],
    [1, 1, 0.65],
    [0.1, 0, 0.72]
  );
  const swimmerFarFlipper = makeMesh(
    new THREE.CapsuleGeometry(0.12, 0.48, 2, 5),
    colors.flipper,
    [0.08, -0.12, -0.48],
    [1, 1, 0.6],
    [-0.1, 0, -0.72]
  );
  const swimmerTailLeft = makeMesh(
    new THREE.CapsuleGeometry(0.15, 0.52, 2, 5),
    colors.flipper,
    [-1.02, 0, 0.18],
    [1, 1, 0.58],
    [0, 0.2, 1.16]
  );
  const swimmerTailRight = makeMesh(
    new THREE.CapsuleGeometry(0.15, 0.52, 2, 5),
    colors.flipper,
    [-1.02, 0, -0.18],
    [1, 1, 0.58],
    [0, -0.2, 1.16]
  );
  swimmer.add(
    swimmerBody,
    swimmerNeck,
    swimmerHead,
    swimmerMuzzle,
    swimmerNose,
    swimmerEyeLeft,
    swimmerEyeRight,
    swimmerFlipper,
    swimmerFarFlipper,
    swimmerTailLeft,
    swimmerTailRight
  );
  swimmer.userData.flipper = swimmerFlipper;
  swimmer.userData.farFlipper = swimmerFarFlipper;
  swimmer.userData.tailLeft = swimmerTailLeft;
  swimmer.userData.tailRight = swimmerTailRight;
  swimmer.scale.setScalar(0.82 + index * 0.07);
  swimmer.position.set(-8 + index * 4.8, -0.62, -2.8 - (index % 3) * 1.35);
  world.add(swimmer);
  swimmers.push(swimmer);
};

for (let index = 0; index < 4; index += 1) {
  createSwimmer(index);
}

const guestStarts = [
  new THREE.Vector3(-6.2, -0.78, 1.25),
  new THREE.Vector3(6.1, -0.8, 0.25),
  new THREE.Vector3(0, -0.82, 4)
];
const guestTargets = [
  new THREE.Vector3(-2.55, 0.58, 0.9),
  new THREE.Vector3(1.5, 0.55, 2.05),
  new THREE.Vector3(-1.25, 0.25, 1.8)
];
const guestChonkerTargets = [
  new THREE.Vector3(-3.35, 0.38, 1),
  new THREE.Vector3(1.2, 0.35, 2.25),
  new THREE.Vector3(-1.8, 0.08, 2.05)
];
const guestEdges = [
  new THREE.Vector3(-4.45, -0.72, 0.66),
  new THREE.Vector3(4.45, -0.72, 0.28),
  new THREE.Vector3(0, -0.72, 3.15)
];
const guestEntryHeadings = [-0.08, Math.PI, Math.PI * 0.82];
const guestHeadings = [-0.08, 0, Math.PI * 0.82];
const guestVelocities = [
  new THREE.Vector3(-2.8, 2.2, 0.4),
  new THREE.Vector3(2.8, 2.2, 0.3),
  new THREE.Vector3(0, 2.4, 2.2)
];
const guestAnimals = [];
const rockSurfaceRay = new THREE.Raycaster();
const rockSurfaceProbe = new THREE.Vector3();
const rockSurfaceHit = new THREE.Vector3();
const rockSurfaceDown = new THREE.Vector3(0, -1, 0);

const rockSurfaceHeight = (x, z) => {
  rockSurfaceProbe.set(x, 4, z);
  world.localToWorld(rockSurfaceProbe);
  rockSurfaceRay.set(rockSurfaceProbe, rockSurfaceDown);
  const intersection = rockSurfaceRay.intersectObjects([rockTop, rock], false)[0];
  if (!intersection) return null;
  rockSurfaceHit.copy(intersection.point);
  world.worldToLocal(rockSurfaceHit);
  return rockSurfaceHit.y;
};

const groundOnRock = (target, offset) => {
  let x = target.x;
  let z = target.z;
  for (let attempt = 0; attempt < 12; attempt += 1) {
    const height = rockSurfaceHeight(x, z);
    if (height !== null) {
      target.set(x, height + offset, z);
      return;
    }
    x *= 0.92;
    z *= 0.92;
  }
  target.set(0, offset, 0);
};

const findRockRim = (edge, target, offset, rim) => {
  for (let step = 1; step <= 30; step += 1) {
    const progress = step / 30;
    rim.lerpVectors(edge, target, progress);
    const height = rockSurfaceHeight(rim.x, rim.z);
    if (height !== null) {
      rim.y = height + offset;
      return;
    }
  }
  rim.copy(target);
};

for (let index = 0; index < 3; index += 1) {
  const guest = swimmers[index + 1].clone(true);
  guest.visible = false;
  guest.scale.setScalar(0.46 + index * 0.01);
  guest.position.copy(guestStarts[index]);
  guest.rotation.set(0, guestHeadings[index], 0);
  guest.userData = {
    phase: "away",
    phaseStarted: 0,
    delay: index * 0.22,
    target: guestTargets[index].clone(),
    desiredTarget: guestTargets[index].clone(),
    rim: guestEdges[index].clone(),
    edge: guestEdges[index],
    start: guestStarts[index],
    entryHeading: guestEntryHeadings[index],
    heading: guestHeadings[index],
    baseScale: 0.46 + index * 0.01,
    chonkerScale: 0.32 + index * 0.01,
    exitStart: new THREE.Vector3(),
    velocity: guestVelocities[index]
  };
  world.add(guest);
  guestAnimals.push(guest);
}

const visitorSeal = swimmers[0].clone(true);
visitorSeal.visible = false;
visitorSeal.scale.setScalar(0.96);
world.add(visitorSeal);

const visitorStart = new THREE.Vector3(0, -0.72, 4.2);
const visitorEdge = new THREE.Vector3(0, -0.72, 3.15);
const visitorRock = new THREE.Vector3(0, 0.22, 2.2);
const visitorRim = visitorEdge.clone();
const visitorExitVelocity = new THREE.Vector3(0, 2.6, 2.8);
const visitorHeading = Math.PI / 2;

const poopGroup = new THREE.Group();
poopGroup.visible = false;
world.add(poopGroup);

poopGroup.add(
  makeMesh(new THREE.SphereGeometry(0.22, 7, 5), colors.poop, [0, 0, 0], [1.2, 0.55, 1], [0, 0, 0]),
  makeMesh(new THREE.SphereGeometry(0.17, 7, 5), colors.poop, [0, 0.17, 0], [1, 0.65, 1], [0, 0, 0]),
  makeMesh(new THREE.ConeGeometry(0.12, 0.22, 6), colors.poop, [0, 0.34, 0], [1, 1, 1], [0, 0, 0])
);

for (let index = 0; index < 3; index += 1) {
  const wisp = makeMesh(
    new THREE.CapsuleGeometry(0.025, 0.3, 2, 4),
    colors.stink,
    [-0.18 + index * 0.18, 0.58, 0],
    [1, 1, 1],
    [0, 0, index % 2 ? -0.2 : 0.2]
  );
  wisp.userData.phase = index * 1.7;
  poopGroup.add(wisp);
}

const burpCloud = new THREE.Group();
burpCloud.visible = false;
world.add(burpCloud);

for (let index = 0; index < 5; index += 1) {
  const puff = makeMesh(
    new THREE.IcosahedronGeometry(0.18 + index * 0.025, 1),
    colors.stink,
    [index * 0.2, Math.sin(index) * 0.12, (index % 2) * 0.12],
    [1, 1, 1],
    [0, 0, 0]
  );
  puff.castShadow = false;
  puff.userData.phase = index * 0.9;
  burpCloud.add(puff);
}

const burpTarget = new THREE.Vector3();

const foamLines = [];

for (let lineIndex = 0; lineIndex < 5; lineIndex += 1) {
  const points = [];
  for (let pointIndex = 0; pointIndex < 16; pointIndex += 1) {
    points.push(new THREE.Vector3(-8 + pointIndex, -0.84, -3 - lineIndex * 2));
  }
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color: "#c8f2df" }));
  line.userData.phase = lineIndex * 0.9;
  world.add(line);
  foamLines.push(line);
}

const seasonGroups = {
  spring: new THREE.Group(),
  summer: new THREE.Group(),
  fall: new THREE.Group(),
  xmas: new THREE.Group()
};
Object.values(seasonGroups).forEach((group) => {
  group.visible = false;
  world.add(group);
});
const xmasGroup = seasonGroups.xmas;

const lightColors = ["#ff3b4e", "#ffd23d", "#3df07a", "#4fb4ff", "#ff7de9"];
const xmasBulbs = [];
const bulbGeometry = new THREE.SphereGeometry(0.06, 10, 8);

const addBulb = (parent, position, index) => {
  const bulb = new THREE.Mesh(bulbGeometry, new THREE.MeshBasicMaterial({ color: lightColors[index % lightColors.length] }));
  bulb.position.copy(position);
  bulb.userData.base = new THREE.Color(lightColors[index % lightColors.length]);
  bulb.userData.phase = index * 0.7;
  parent.add(bulb);
  xmasBulbs.push(bulb);
};

const xmasTree = new THREE.Group();
const treeMaterial = new THREE.MeshStandardMaterial({ color: "#1f8a4c", roughness: 0.8 });
const treeDarkMaterial = new THREE.MeshStandardMaterial({ color: "#16673a", roughness: 0.85 });
xmasTree.add(makeMesh(new THREE.CylinderGeometry(0.14, 0.18, 0.4, 12), new THREE.MeshStandardMaterial({ color: "#6b3f22", roughness: 1 }), [0, 0.2, 0], [1, 1, 1], [0, 0, 0]));
[[0.9, 0.85, 0.72], [0.72, 0.75, 1.22], [0.52, 0.65, 1.66]].forEach(([radius, height, y], tier) => {
  xmasTree.add(makeMesh(new THREE.ConeGeometry(radius, height, 22), tier % 2 ? treeDarkMaterial : treeMaterial, [0, y, 0], [1, 1, 1], [0, 0, 0]));
  const count = 9 - tier * 2;
  for (let index = 0; index < count; index += 1) {
    const angle = (index / count) * Math.PI * 2 + tier * 0.5;
    const r = radius * 0.78;
    addBulb(xmasTree, new THREE.Vector3(Math.cos(angle) * r, y - height * 0.32, Math.sin(angle) * r), index + tier * 3);
  }
});
const treeStar = makeMesh(
  new THREE.OctahedronGeometry(0.2, 0),
  new THREE.MeshBasicMaterial({ color: "#ffe066" }),
  [0, 2.12, 0],
  [1, 1.2, 0.5],
  [0, 0, 0]
);
xmasTree.add(treeStar);
[[-0.45, 0.12, 0.55, "#e63950"], [0.5, 0.1, 0.45, "#3d8bff"], [0.05, 0.1, 0.75, "#ffd23d"]].forEach(([x, y, z, color]) => {
  xmasTree.add(
    makeMesh(new THREE.BoxGeometry(0.28, 0.24, 0.28), new THREE.MeshStandardMaterial({ color, roughness: 0.6 }), [x, y, z], [1, 1, 1], [0, x, 0]),
    makeMesh(new THREE.BoxGeometry(0.3, 0.05, 0.07), new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.6 }), [x, y + 0.1, z], [1, 1, 1], [0, x, 0])
  );
});

const blossomTree = new THREE.Group();
blossomTree.add(makeMesh(new THREE.CylinderGeometry(0.1, 0.16, 1.1, 10), new THREE.MeshStandardMaterial({ color: "#7a4a2e", roughness: 1 }), [0, 0.55, 0], [1, 1, 1], [0, 0, 0]));
[[0, 1.45, 0, 0.62, "#ffb3d1"], [-0.42, 1.2, 0.1, 0.45, "#ffc8de"], [0.42, 1.22, -0.05, 0.46, "#ff9cc4"], [0.05, 1.15, 0.4, 0.42, "#ffd6e8"], [0, 1.85, 0, 0.36, "#ffc8de"]].forEach(([x, y, z, r, color]) => {
  blossomTree.add(makeMesh(new THREE.IcosahedronGeometry(r, 1), new THREE.MeshStandardMaterial({ color, roughness: 0.7, flatShading: true }), [x, y, z], [1, 0.85, 1], [0, 0, 0]));
});

const pumpkinMaterial = new THREE.MeshStandardMaterial({ color: "#ff8a1f", roughness: 0.6 });
const pumpkinStemMaterial = new THREE.MeshStandardMaterial({ color: "#4f7a2a", roughness: 0.9 });
const makePumpkin = (size) => {
  const pumpkin = new THREE.Group();
  for (let index = 0; index < 6; index += 1) {
    const angle = (index / 6) * Math.PI * 2;
    pumpkin.add(makeMesh(new THREE.SphereGeometry(size * 0.55, 14, 10), pumpkinMaterial, [Math.cos(angle) * size * 0.35, size * 0.5, Math.sin(angle) * size * 0.35], [0.8, 0.95, 0.8], [0, -angle, 0]));
  }
  pumpkin.add(makeMesh(new THREE.CylinderGeometry(size * 0.08, size * 0.12, size * 0.4, 8), pumpkinStemMaterial, [0, size * 1.05, 0], [1, 1, 1], [0.2, 0, 0.15]));
  return pumpkin;
};
const pumpkinPile = new THREE.Group();
[[0, 0, 0, 0.7], [-0.62, 0, 0.32, 0.45], [0.55, 0, 0.38, 0.38], [0.05, 0.62, 0.02, 0.36]].forEach(([x, y, z, size]) => {
  const pumpkin = makePumpkin(size);
  pumpkin.position.set(x, y, z);
  pumpkinPile.add(pumpkin);
});

const centerpieces = { spring: blossomTree, fall: pumpkinPile, xmas: xmasTree };
Object.entries(centerpieces).forEach(([season, piece]) => seasonGroups[season].add(piece));

const makeFlower = (color) => {
  const flower = new THREE.Group();
  flower.add(makeMesh(new THREE.CylinderGeometry(0.015, 0.015, 0.16, 5), pumpkinStemMaterial, [0, 0.08, 0], [1, 1, 1], [0, 0, 0]));
  const petalMaterial = new THREE.MeshStandardMaterial({ color, roughness: 0.7 });
  for (let index = 0; index < 5; index += 1) {
    const angle = (index / 5) * Math.PI * 2;
    flower.add(makeMesh(new THREE.SphereGeometry(0.05, 8, 6), petalMaterial, [Math.cos(angle) * 0.06, 0.17, Math.sin(angle) * 0.06], [1, 0.5, 1], [0, 0, 0]));
  }
  flower.add(makeMesh(new THREE.SphereGeometry(0.035, 8, 6), new THREE.MeshStandardMaterial({ color: "#ffd23d" }), [0, 0.19, 0], [1, 1, 1], [0, 0, 0]));
  return flower;
};
const flowerColors = ["#ff7eb6", "#ffffff", "#b58cff", "#ffd23d", "#ff9e6b"];
const leafColors = ["#ff7a1a", "#e0442b", "#ffb21f", "#a5541c"];

const fallerCount = 700;
const fallerArea = { width: 26, height: 12, depth: 20, floor: -1.2 };
const fallerPositions = new Float32Array(fallerCount * 3);
const fallerColors = new Float32Array(fallerCount * 3);
for (let index = 0; index < fallerCount; index += 1) {
  fallerPositions[index * 3] = (Math.random() - 0.5) * fallerArea.width;
  fallerPositions[index * 3 + 1] = fallerArea.floor + Math.random() * fallerArea.height;
  fallerPositions[index * 3 + 2] = (Math.random() - 0.5) * fallerArea.depth;
}
const fallerGeometry = new THREE.BufferGeometry();
fallerGeometry.setAttribute("position", new THREE.BufferAttribute(fallerPositions, 3));
fallerGeometry.setAttribute("color", new THREE.BufferAttribute(fallerColors, 3));

const paintSprite = (draw) => {
  const spriteCanvas = document.createElement("canvas");
  spriteCanvas.width = 32;
  spriteCanvas.height = 32;
  const context = spriteCanvas.getContext("2d");
  context.fillStyle = "#ffffff";
  draw(context);
  return new THREE.CanvasTexture(spriteCanvas);
};
const fallerTextures = {
  snow: paintSprite((context) => {
    const gradient = context.createRadialGradient(16, 16, 0, 16, 16, 16);
    gradient.addColorStop(0, "rgba(255,255,255,1)");
    gradient.addColorStop(0.5, "rgba(255,255,255,0.8)");
    gradient.addColorStop(1, "rgba(255,255,255,0)");
    context.fillStyle = gradient;
    context.fillRect(0, 0, 32, 32);
  }),
  petal: paintSprite((context) => {
    context.beginPath();
    context.ellipse(16, 16, 9, 13, 0.6, 0, Math.PI * 2);
    context.fill();
  }),
  leaf: paintSprite((context) => {
    context.beginPath();
    context.moveTo(4, 28);
    context.quadraticCurveTo(4, 4, 28, 4);
    context.quadraticCurveTo(28, 28, 4, 28);
    context.fill();
  })
};
const fallerMaterial = new THREE.PointsMaterial({
  size: 6,
  map: fallerTextures.snow,
  vertexColors: true,
  transparent: true,
  depthWrite: false,
  sizeAttenuation: false
});
const fallers = new THREE.Points(fallerGeometry, fallerMaterial);
fallers.frustumCulled = false;
fallers.visible = false;
world.add(fallers);

const seasons = {
  spring: { emoji: "🌸", sky: "#bfe4f2", faller: { texture: "petal", colors: ["#ffb3d1", "#ffd6e8", "#ffffff", "#ff8fbf"], speed: 0.35, sway: 0.7, size: 7 }, speech: "PETALS! ACHOO... BORK!" },
  summer: { emoji: "☀️", sky: "#7bd1df", faller: null, speech: "SUN'S OUT, FLIPPERS OUT!" },
  fall: { emoji: "🎃", sky: "#f3c08f", faller: { texture: "leaf", colors: leafColors, speed: 0.45, sway: 0.9, size: 8 }, speech: "CRUNCHY LEAVES! PUMPKIN BORK!" },
  xmas: { emoji: "🎄", sky: "#a9c7e8", faller: { texture: "snow", colors: ["#ffffff"], speed: 0.7, sway: 0.25, size: 5 }, speech: "HO HO BORK! MERRY XMAS!" }
};

const rimSpots = [];
const centerpieceSpots = [];
const sealScreenBox = new THREE.Box3();
const pieceScreenBox = new THREE.Box3();
const projectedCorner = new THREE.Vector3();
const homeView = new THREE.Matrix4();

const placeSeasonDecor = () => {
  world.updateMatrixWorld(true);
  const rimCount = 22;
  for (let index = 0; index < rimCount; index += 1) {
    const angle = Math.PI * 0.05 + (index / (rimCount - 1)) * Math.PI * 0.9;
    const spot = new THREE.Vector3(Math.cos(angle) * 3.6 - 0.25, 0, Math.sin(angle) * 1.75);
    const height = rockSurfaceHeight(spot.x, spot.z);
    if (height === null) continue;
    spot.y = height + 0.05;
    rimSpots.push(spot);
    addBulb(xmasGroup, spot, index);
    if (index % 2 === 0) {
      const flower = makeFlower(flowerColors[(index / 2) % flowerColors.length]);
      flower.position.copy(spot).setY(height - 0.02);
      seasonGroups.spring.add(flower);
    }
    if (index % 4 === 1) {
      const pumpkin = makePumpkin(0.22);
      pumpkin.position.copy(spot).setY(height - 0.03);
      seasonGroups.fall.add(pumpkin);
    } else if (index % 4 === 3) {
      const leaf = makeMesh(new THREE.BoxGeometry(0.2, 0.02, 0.12), new THREE.MeshStandardMaterial({ color: leafColors[index % leafColors.length] }), [spot.x, height, spot.z], [1, 1, 1], [0, index, 0]);
      seasonGroups.fall.add(leaf);
    }
  }
  for (let x = -3.4; x <= 3.4; x += 0.2) {
    for (let z = -2.2; z <= 2.2; z += 0.2) {
      const height = rockSurfaceHeight(x, z);
      if (height !== null && height > -0.2) centerpieceSpots.push(new THREE.Vector3(x, height - 0.05, z));
    }
  }
};

const screenBoxOf = (localBox, offset, scale, target) => {
  target.makeEmpty();
  for (let corner = 0; corner < 8; corner += 1) {
    projectedCorner.set(
      corner & 1 ? localBox.max.x : localBox.min.x,
      corner & 2 ? localBox.max.y : localBox.min.y,
      corner & 4 ? localBox.max.z : localBox.min.z
    ).multiplyScalar(scale).add(offset).applyMatrix4(homeView);
    target.expandByPoint(projectedCorner);
  }
  return target;
};

const overlapArea = (a, b) => Math.max(0, Math.min(a.max.x, b.max.x) - Math.max(a.min.x, b.min.x)) *
  Math.max(0, Math.min(a.max.y, b.max.y) - Math.max(a.min.y, b.min.y));

const uiScreenBoxes = () => {
  const wrap = sceneWrap.getBoundingClientRect();
  return [...sceneWrap.querySelectorAll(".stats-panel, .actions-panel, .speech, .costume-button, .weight-tag, .sun-label")]
    .map((element) => element.getBoundingClientRect())
    .filter((rect) => rect.width > 0 && rect.height > 0)
    .map((rect) => new THREE.Box3(
      new THREE.Vector3(((rect.left - wrap.left) / wrap.width) * 2 - 1, 1 - ((rect.bottom - wrap.top) / wrap.height) * 2, 0),
      new THREE.Vector3(((rect.right - wrap.left) / wrap.width) * 2 - 1, 1 - ((rect.top - wrap.top) / wrap.height) * 2, 0)
    ));
};

const localBoxes = {};

const worldLocalBox = (object) => {
  world.updateMatrixWorld(true);
  const box = new THREE.Box3();
  const part = new THREE.Box3();
  object.traverseVisible((child) => {
    if (!child.isMesh) return;
    child.geometry.computeBoundingBox();
    box.union(part.copy(child.geometry.boundingBox).applyMatrix4(child.matrixWorld));
  });
  world.worldToLocal(box.min);
  world.worldToLocal(box.max);
  return box;
};

const measureDecor = () => {
  localBoxes.seal = worldLocalBox(sealRoot);
  Object.entries(centerpieces).forEach(([season, piece]) => {
    localBoxes[season] = worldLocalBox(piece);
  });
};

const placeCenterpieces = () => {
  if (!centerpieceSpots.length || !localBoxes.seal) return;
  camera.updateMatrixWorld(true);
  homeView.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const sealBox = screenBoxOf(localBoxes.seal, new THREE.Vector3(), 1, sealScreenBox).expandByScalar(0.03);
  const sealCenter = sealBox.getCenter(new THREE.Vector3());
  const panels = uiScreenBoxes();
  Object.entries(centerpieces).forEach(([season, piece]) => {
    const pieceLocal = localBoxes[season];
    let best = null;
    [1, 0.8, 0.65, 0.5].forEach((scale) => {
      centerpieceSpots.forEach((spot) => {
        const box = screenBoxOf(pieceLocal, spot, scale, pieceScreenBox);
        const outside = Math.max(0, -0.96 - box.min.x) + Math.max(0, box.max.x - 0.96) + Math.max(0, -0.96 - box.min.y) + Math.max(0, box.max.y - 0.96);
        const area = (box.max.x - box.min.x) * (box.max.y - box.min.y);
        const sealHit = overlapArea(box, sealBox) / area;
        const panelHit = panels.reduce((sum, panel) => sum + overlapArea(box, panel), 0) / area;
        const center = box.getCenter(projectedCorner);
        const score = outside * 40 + sealHit * 30 + panelHit * 6 + (1 - scale) * 3 + Math.hypot(center.x - sealCenter.x, (center.y - sealCenter.y) * 0.6) * 0.25;
        if (!best || score < best.score) best = { score, spot: spot.clone(), scale };
      });
    });
    piece.position.copy(best.spot);
    piece.scale.setScalar(best.scale);
  });
};

const updateSeason = (seconds, delta) => {
  const faller = seasons[state.season].faller;
  if (faller) {
    const positions = fallerGeometry.attributes.position;
    for (let index = 0; index < fallerCount; index += 1) {
      let y = positions.getY(index) - delta * faller.speed * (1 + (index % 7) * 0.17);
      if (y < fallerArea.floor) y += fallerArea.height;
      positions.setY(index, y);
      positions.setX(index, positions.getX(index) + Math.sin(seconds * 0.8 + index) * delta * faller.sway);
    }
    positions.needsUpdate = true;
  }
  if (state.season === "xmas") {
    xmasBulbs.forEach((bulb) => {
      const glow = 0.35 + 0.65 * (Math.sin(seconds * 3 + bulb.userData.phase) > -0.2 ? 1 : 0);
      bulb.material.color.copy(bulb.userData.base).multiplyScalar(glow);
    });
    treeStar.rotation.y = seconds * 1.2;
    treeStar.scale.setScalar(1 + Math.sin(seconds * 4) * 0.08);
  }
};

const clamp = (value) => Math.max(0, Math.min(100, value));

const updateBars = () => {
  Object.entries(ui).forEach(([key, item]) => {
    const value = Math.round(state[key]);
    item.value.textContent = String(value).padStart(2, "0");
    item.bar.style.width = `${value}%`;
    item.bar.style.backgroundColor = value < 25 ? "#ff654f" : "#55e0aa";
  });
};

const setSpeech = (message) => {
  speech.textContent = message;
};

let audioContext;

const createSealTone = (start, frequency, duration, volume) => {
  const oscillator = audioContext.createOscillator();
  const filter = audioContext.createBiquadFilter();
  const gain = audioContext.createGain();
  oscillator.type = "sawtooth";
  oscillator.frequency.setValueAtTime(frequency, start);
  oscillator.frequency.exponentialRampToValueAtTime(frequency * 0.55, start + duration * 0.58);
  oscillator.frequency.exponentialRampToValueAtTime(frequency * 0.82, start + duration);
  filter.type = "lowpass";
  filter.frequency.setValueAtTime(1250, start);
  filter.Q.setValueAtTime(4.5, start);
  gain.gain.setValueAtTime(0.0001, start);
  gain.gain.exponentialRampToValueAtTime(Math.min(volume * 2.4, 0.42), start + 0.025);
  gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
  oscillator.connect(filter);
  filter.connect(gain);
  gain.connect(audioContext.destination);
  oscillator.start(start);
  oscillator.stop(start + duration);
};

const playSealSound = (sound) => {
  if (!state.soundEnabled) return;
  audioContext ??= new AudioContext();
  if (audioContext.state === "suspended") audioContext.resume();
  const now = audioContext.currentTime + 0.015;
  if (sound === "bark") {
    createSealTone(now, 330, 0.2, 0.16);
    createSealTone(now + 0.24, 390, 0.18, 0.13);
  }
  if (sound === "honk") {
    createSealTone(now, 210, 0.46, 0.14);
  }
  if (sound === "snore") {
    createSealTone(now, 145, 0.58, 0.08);
    createSealTone(now + 0.66, 120, 0.52, 0.06);
  }
  if (sound === "achievement") {
    createSealTone(now, 260, 0.2, 0.15);
    createSealTone(now + 0.22, 360, 0.2, 0.15);
    createSealTone(now + 0.44, 510, 0.4, 0.17);
  }
  if (sound === "song") {
    [430, 430, 270, 430, 270, 270].forEach((frequency, index) => {
      createSealTone(now + index * 0.19, frequency, 0.17, 0.12);
    });
  }
  if (sound === "burp") {
    createSealTone(now, 125, 0.72, 0.18);
    createSealTone(now + 0.12, 92, 0.78, 0.14);
  }
};

const updateSoundToggle = () => {
  soundToggle.textContent = state.soundEnabled ? "SOUND ON" : "SOUND OFF";
  soundToggle.setAttribute("aria-pressed", String(state.soundEnabled));
};

const toggleSound = () => {
  state.soundEnabled = !state.soundEnabled;
  localStorage.setItem("seagotchi-sound", state.soundEnabled ? "on" : "off");
  updateSoundToggle();
  setSpeech(state.soundEnabled ? "AE AE AU AE AU AU!" : "QUIET COVE MODE.");
  if (state.soundEnabled) playSealSound("song");
};

const updateDay = () => {
  dayNumber.textContent = String(state.day).padStart(2, "0");
};

const setCostumePanel = (open) => {
  costumePanel.hidden = !open;
  costumeButton.setAttribute("aria-expanded", String(open));
  costumeButton.setAttribute("aria-label", open ? "Close costume closet" : "Open costume closet");
};

const applyCoat = (coat, announce = false) => {
  const selected = coatMaterials[coat] ? coat : "brown";
  state.coat = selected;
  const material = coatMaterials[selected];
  [body, neck, head].forEach((part) => {
    part.material = material.fur;
  });
  [belly, muzzle, lowerJaw].forEach((part) => {
    part.material = material.light;
  });
  [ear, frontFlipper, farFlipper, tailLeft, tailRight].forEach((part) => {
    part.material = material.flipper;
  });
  document.querySelectorAll("[data-coat]").forEach((option) => {
    option.setAttribute("aria-checked", String(option.dataset.coat === selected));
  });
  localStorage.setItem("seagotchi-coat", selected);
  if (announce) setSpeech(`${selected.toUpperCase()} COAT. COVE READY!`);
};

const applyHat = (hat, announce = false) => {
  const selected = Object.hasOwn(hats, hat) ? hat : "none";
  state.hat = selected;
  Object.entries(hats).forEach(([name, item]) => {
    if (item) item.visible = name === selected;
  });
  document.querySelectorAll("[data-hat]").forEach((option) => {
    option.setAttribute("aria-checked", String(option.dataset.hat === selected));
  });
  localStorage.setItem("seagotchi-hat", selected);
  if (announce) {
    const names = {
      none: "NATURAL LOOK. BORK!",
      crown: "KING OF THE ROCK!",
      blue: "BLUE TIDE STYLE!",
      viking: "VIKING OF THE COVE!",
      wig: "GOLDEN LOCKS. FABULOUS!",
      party: "IT'S MY BIRTHDAY? BORK!",
      chef: "CHEF BLUBBER. FISH TONIGHT!",
      propeller: "PREPARE FOR TAKEOFF!",
      pirate: "ARRR! THIS ROCK BE MINE!",
      cowboy: "YEEHAW, PARTNER!",
      duck: "QUACK? I MEAN... BORK!",
      top: "VERY FANCY. MUCH BORK.",
      wizard: "ABRA-CA-BORK!",
      flower: "SMELLS LIKE SPRING!",
      bunny: "HOP HOP... FLOP!",
      santa: "HO HO HO! BORK BORK BORK!"
    };
    setSpeech(names[selected]);
  }
};

const setSeasonMenu = (open) => {
  seasonMenu.hidden = !open;
  seasonButton.setAttribute("aria-expanded", String(open));
};

const applySeason = (season, announce = false) => {
  const selected = seasons[season] ? season : "summer";
  const leavingXmas = state.season === "xmas" && selected !== "xmas";
  state.season = selected;
  const config = seasons[selected];
  Object.entries(seasonGroups).forEach(([name, group]) => {
    group.visible = name === selected;
  });
  const sky = new THREE.Color(config.sky);
  scene.background.copy(sky);
  scene.fog.color.copy(sky);
  fallers.visible = Boolean(config.faller);
  if (config.faller) {
    fallerMaterial.map = fallerTextures[config.faller.texture];
    fallerMaterial.userData.size = config.faller.size;
    fallerMaterial.needsUpdate = true;
    const tint = new THREE.Color();
    for (let index = 0; index < fallerCount; index += 1) {
      tint.set(config.faller.colors[index % config.faller.colors.length]);
      fallerColors.set([tint.r, tint.g, tint.b], index * 3);
    }
    fallerGeometry.attributes.color.needsUpdate = true;
    resize();
  }
  seasonBadge.textContent = config.emoji;
  seasonButton.setAttribute("aria-label", `Choose season, now ${selected}`);
  seasonMenu.querySelectorAll("[data-season]").forEach((option) => {
    option.setAttribute("aria-checked", String(option.dataset.season === selected));
  });
  localStorage.setItem("seagotchi-season", selected);
  if (!announce) return;
  if (selected === "xmas") {
    if (state.hat !== "santa") {
      state.hatBeforeXmas = state.hat;
      localStorage.setItem("seagotchi-hat-before-xmas", state.hat);
    }
    applyHat("santa");
    playSealSound("song");
  } else if (leavingXmas && state.hat === "santa") {
    applyHat(state.hatBeforeXmas);
  }
  setSpeech(config.speech);
};

const updateShareButton = () => {
  shareButton.setAttribute("aria-pressed", String(state.sharing));
  shareLabel.textContent = state.sharing ? "KICK OUT GUESTS" : "SHARE ROCK";
};

const inviteGuests = (seconds) => {
  if (state.action === "feed" || state.action === "swim") return;
  if (state.ambientEvent) finishAmbientEvent(seconds);
  if (state.sleeping) {
    state.sleeping = false;
    state.action = "idle";
    sleepLabel.textContent = "PUT TO SLEEP";
  }
  state.sharing = true;
  swimmers.forEach((swimmer) => {
    swimmer.visible = false;
  });
  world.updateMatrixWorld(true);
  guestAnimals.forEach((guest, index) => {
    const clearance = Math.max(0, Math.min(1, (state.feeds - 3) / 5));
    const guestScale = guest.userData.baseScale +
      (guest.userData.chonkerScale - guest.userData.baseScale) * clearance;
    guest.userData.target.lerpVectors(guestTargets[index], guestChonkerTargets[index], clearance);
    groundOnRock(guest.userData.target, guestScale * 0.36);
    findRockRim(guest.userData.edge, guest.userData.target, guestScale * 0.36, guest.userData.rim);
    guest.userData.desiredTarget.copy(guest.userData.target);
    guest.scale.setScalar(guestScale);
    guest.visible = true;
    guest.position.copy(guest.userData.start);
    guest.rotation.set(0, guest.userData.entryHeading, 0);
    guest.userData.phase = "entering";
    guest.userData.phaseStarted = seconds;
  });
  updateShareButton();
  setSpeech("COME UP! ROOM FOR THREE SMALL FRIENDS.");
  playSealSound("song");
};

const kickGuests = (seconds) => {
  state.sharing = false;
  state.shareKickStarted = seconds;
  guestAnimals.forEach((guest) => {
    if (!guest.visible) return;
    guest.userData.exitStart.copy(guest.position);
    guest.userData.phase = "exiting";
    guest.userData.phaseStarted = seconds;
  });
  updateShareButton();
  setSpeech("OFF MY ROCK! SPLASH TIME!");
  playSealSound("bark");
};

const toggleShare = () => {
  const seconds = performance.now() / 1000;
  if (state.sharing) kickGuests(seconds);
  else inviteGuests(seconds);
};

const updateGuests = (seconds) => {
  world.updateMatrixWorld(true);
  guestAnimals.forEach((guest, index) => {
    const data = guest.userData;
    if (data.phase === "away") return;
    const clearance = Math.max(0, Math.min(1, (state.feeds - 3) / 5));
    const guestScale = data.baseScale + (data.chonkerScale - data.baseScale) * clearance;
    data.desiredTarget.lerpVectors(guestTargets[index], guestChonkerTargets[index], clearance);
    groundOnRock(data.desiredTarget, guestScale * 0.36);
    data.target.lerp(data.desiredTarget, data.phase === "settled" ? 0.08 : 0.2);
    guest.scale.setScalar(guestScale);
    if (data.phase === "entering") {
      const elapsed = seconds - data.phaseStarted - data.delay;
      if (elapsed <= 0) {
        guest.position.copy(data.start);
        guest.position.y += Math.sin(seconds * 2.5 + index) * 0.06;
        return;
      }
      const progress = Math.min(elapsed / 2.1, 1);
      if (progress < 0.58) {
        const swimProgress = progress / 0.58;
        const swimEase = swimProgress * swimProgress * (3 - 2 * swimProgress);
        guest.position.lerpVectors(data.start, data.edge, swimEase);
        guest.position.y += Math.sin(seconds * 5 + index) * 0.035;
        guest.rotation.z = Math.sin(swimProgress * Math.PI * 2) * 0.025;
      } else if (progress < 0.8) {
        const climbProgress = (progress - 0.58) / 0.22;
        const climbEase = climbProgress * climbProgress * (3 - 2 * climbProgress);
        guest.position.lerpVectors(data.edge, data.rim, climbEase);
        guest.position.y += Math.sin(climbProgress * Math.PI) * 0.1;
        const direction = Math.sign(data.rim.x - data.edge.x || 1);
        guest.rotation.z = Math.sin(climbProgress * Math.PI) * direction * 0.18;
      } else {
        const crawlProgress = (progress - 0.8) / 0.2;
        const crawlEase = crawlProgress * crawlProgress * (3 - 2 * crawlProgress);
        guest.position.lerpVectors(data.rim, data.target, crawlEase);
        const surface = rockSurfaceHeight(guest.position.x, guest.position.z);
        if (surface !== null) guest.position.y = surface + guestScale * 0.36;
        guest.position.y += Math.sin(crawlProgress * Math.PI) * 0.045;
        const landingHeading = index === 1 ? Math.PI * 2 : data.heading;
        guest.rotation.y = THREE.MathUtils.lerp(data.entryHeading, landingHeading, crawlEase);
        guest.rotation.z *= 0.8;
      }
      if (progress === 1) {
        data.phase = "settled";
        data.phaseStarted = seconds;
        guest.position.copy(data.target);
        guest.rotation.set(0, data.heading, 0);
      }
      return;
    }
    if (data.phase === "settled") {
      const restElapsed = seconds - data.phaseStarted;
      const landingBounce = Math.sin(restElapsed * 10) * Math.exp(-restElapsed * 6) * 0.025;
      guest.position.copy(data.target);
      guest.position.y += landingBounce + Math.sin(seconds * 1.7 + index) * 0.012;
      guest.rotation.z = Math.sin(restElapsed * 8) * Math.exp(-restElapsed * 4) * 0.08;
      return;
    }
    if (data.phase === "exiting") {
      const elapsed = seconds - data.phaseStarted;
      guest.position.copy(data.exitStart).addScaledVector(data.velocity, elapsed);
      guest.position.y -= 4.9 * elapsed * elapsed;
      guest.rotation.z = (index % 2 ? -1 : 1) * elapsed * (3.2 + index * 0.3);
      if ((elapsed > 0.3 && guest.position.y < -0.72) || elapsed >= 1.2) {
        guest.visible = false;
        guest.position.copy(data.start);
        guest.rotation.set(0, data.heading, 0);
        data.phase = "away";
      }
    }
  });
  if (
    !state.sharing &&
    state.ambientEvent !== "climb" &&
    guestAnimals.every((guest) => guest.userData.phase === "away")
  ) {
    swimmers.forEach((swimmer) => {
      swimmer.visible = true;
    });
  }
};

const startAmbientEvent = (seconds) => {
  const events = ["climb", "poop", "burp"];
  state.ambientEvent = events[state.ambientIndex % events.length];
  state.ambientIndex += 1;
  state.ambientStarted = seconds;
  if (state.ambientEvent === "climb") {
    swimmers.forEach((swimmer) => {
      swimmer.visible = false;
    });
    world.updateMatrixWorld(true);
    groundOnRock(visitorRock, 0.32);
    findRockRim(visitorEdge, visitorRock, 0.32, visitorRim);
    visitorSeal.visible = true;
    visitorSeal.position.copy(visitorStart);
    visitorSeal.rotation.set(0, visitorHeading, 0);
    setSpeech("HEY! THIS IS MY ROCK!");
    playSealSound("bark");
  }
  if (state.ambientEvent === "poop") {
    poopGroup.visible = true;
    setSpeech("UH-OH... THE TIDE WILL GET THAT.");
    playSealSound("honk");
  }
  if (state.ambientEvent === "burp") {
    burpCloud.visible = true;
    setSpeech("BUUUURP! THAT WAS A STINKY ONE.");
    playSealSound("burp");
  }
};

const finishAmbientEvent = (seconds) => {
  visitorSeal.visible = false;
  poopGroup.visible = false;
  burpCloud.visible = false;
  if (!state.sharing && guestAnimals.every((guest) => guest.userData.phase === "away")) {
    swimmers.forEach((swimmer) => {
      swimmer.visible = true;
    });
  }
  state.ambientEvent = null;
  state.nextAmbientAt = seconds + 20 + Math.random() * 20;
  setSpeech("BORK! THE TIDE IS NICE.");
};

const maxFeeds = 12;

const updateSize = () => {
  const growth = state.feeds;
  sealMorph.scale.set(
    1 + growth * 0.055,
    1 + growth * 0.042,
    1 + growth * 0.065
  );
  if (growth === 0) weightValue.textContent = "SLEEK";
  if (growth >= 1) weightValue.textContent = "FAT-FAT";
  if (growth >= 3) weightValue.textContent = "SUPER-FAT";
  if (growth >= 5) weightValue.textContent = "UBER-FAT";
  if (growth >= 8) weightValue.textContent = "CHONKERS";
};

const showAchievement = () => {
  if (state.achievement) return;
  state.achievement = true;
  achievement.classList.add("visible");
  createConfetti();
  setSpeech("BORK! I HAVE BECOME UNSTOPPABLE.");
  playSealSound("achievement");
  window.setTimeout(() => achievement.classList.remove("visible"), 4200);
};

const createConfetti = () => {
  const colors = ["#ffd15c", "#ff654f", "#55e0aa", "#d9f7e8", "#1496c4"];
  confettiLayer.replaceChildren();
  for (let index = 0; index < 72; index += 1) {
    const confetti = document.createElement("span");
    const sway = Math.round(Math.random() * 160 - 80);
    const turn = Math.round(Math.random() * 720 + 360);
    const size = Math.round(Math.random() * 5 + 5);
    confetti.className = "confetti";
    confetti.style.setProperty("--x", `${Math.random() * 100}%`);
    confetti.style.setProperty("--sway", `${sway}px`);
    confetti.style.setProperty("--sway-back", `${Math.round(sway * -0.55)}px`);
    confetti.style.setProperty("--turn", `${turn}deg`);
    confetti.style.setProperty("--turn-mid", `${Math.round(turn * 0.4)}deg`);
    confetti.style.setProperty("--turn-late", `${Math.round(turn * 0.72)}deg`);
    confetti.style.setProperty("--delay", `${Math.random() * 0.55}s`);
    confetti.style.setProperty("--duration", `${Math.random() * 1.2 + 2.6}s`);
    confetti.style.setProperty("--size", `${size}px`);
    confetti.style.setProperty("--height", `${Math.round(size * 1.7)}px`);
    confetti.style.setProperty("--color", colors[index % colors.length]);
    confettiLayer.append(confetti);
  }
  window.setTimeout(() => confettiLayer.replaceChildren(), 4400);
};

const feed = () => {
  if (state.action === "feed" || state.action === "swim") return;
  if (state.sleeping) {
    state.sleeping = false;
    sleepLabel.textContent = "PUT TO SLEEP";
  }
  state.action = "feed";
  state.actionStarted = performance.now();
  feedButton.disabled = true;
  swimButton.disabled = true;
  shareButton.disabled = true;
  fishGroup.visible = true;
  fishGroup.scale.setScalar(1);
  fishGroup.rotation.set(0, Math.PI, 0);
  state.food = clamp(state.food + 18);
  state.happy = clamp(state.happy + 5);
  setSpeech("FISH! FISH! FISH!");
  playSealSound("bark");
  updateBars();
  window.setTimeout(() => {
    state.feeds = Math.min(maxFeeds, state.feeds + 1);
    updateSize();
    fishGroup.visible = false;
    fishGroup.scale.setScalar(1);
    feedButton.disabled = false;
    swimButton.disabled = false;
    shareButton.disabled = false;
    state.action = "idle";
    setSpeech(state.feeds >= 6 ? "ONE MORE COULD NOT HURT..." : "TASTES LIKE THE PACIFIC.");
    if (state.feeds >= 8) showAchievement();
  }, 1450);
};

const toggleSleep = () => {
  if (state.action === "swim") return;
  state.sleeping = !state.sleeping;
  state.action = state.sleeping ? "sleep" : "idle";
  state.actionStarted = performance.now();
  sleepLabel.textContent = state.sleeping ? "WAKE UP" : "PUT TO SLEEP";
  setSpeech(state.sleeping ? "HONK... SHOOO... HONK..." : "THE SUN IS BACK!");
  playSealSound(state.sleeping ? "snore" : "honk");
};

const createHearts = () => {
  for (let index = 0; index < 5; index += 1) {
    const heart = document.createElement("span");
    heart.className = "heart";
    heart.textContent = "♥";
    heart.style.setProperty("--drift", `${(index - 2) * 42}px`);
    heart.style.animationDelay = `${index * 0.09}s`;
    heartLayer.append(heart);
    window.setTimeout(() => heart.remove(), 1700);
  }
};

const pet = () => {
  if (state.action === "swim") return;
  state.action = "pet";
  state.actionStarted = performance.now();
  state.happy = clamp(state.happy + 15);
  setSpeech("BORK BORK! DO THAT AGAIN.");
  playSealSound("song");
  createHearts();
  updateBars();
  window.setTimeout(() => {
    if (state.action === "pet") state.action = "idle";
  }, 1300);
};

const swim = () => {
  if (state.action === "feed" || state.action === "swim") return;
  if (state.ambientEvent) finishAmbientEvent(performance.now() / 1000);
  state.sleeping = false;
  sleepLabel.textContent = "PUT TO SLEEP";
  state.action = "swim";
  state.actionStarted = performance.now();
  state.swimDuration = 3000 + Math.random() * 2000;
  feedButton.disabled = true;
  sleepButton.disabled = true;
  petButton.disabled = true;
  swimButton.disabled = true;
  shareButton.disabled = true;
  swimButton.setAttribute("aria-busy", "true");
  swimLabel.textContent = "SWIMMING";
  setSpeech("SPLASH! COVE LAP TIME.");
  playSealSound("honk");
  window.setTimeout(() => {
    if (state.action !== "swim") return;
    state.action = "idle";
    sealRoot.position.copy(sealRestPosition);
    sealRoot.rotation.set(0, -0.2, 0);
    sealRoot.scale.setScalar(1);
    frontFlipper.rotation.z = 1.02;
    farFlipper.rotation.z = -0.92;
    tailLeft.rotation.z = 1.15;
    tailRight.rotation.z = 1.15;
    feedButton.disabled = false;
    sleepButton.disabled = false;
    petButton.disabled = false;
    swimButton.disabled = false;
    shareButton.disabled = false;
    swimButton.removeAttribute("aria-busy");
    swimLabel.textContent = "GO SWIM";
    const slimmed = state.feeds > 0;
    state.feeds = Math.max(0, state.feeds - 1);
    updateSize();
    setSpeech(slimmed ? "BEST LAP YET. FEELING LIGHTER!" : "BEST LAP YET. BORK!");
    playSealSound("bark");
  }, state.swimDuration);
};

feedButton.addEventListener("click", feed);
sleepButton.addEventListener("click", toggleSleep);
petButton.addEventListener("click", pet);
swimButton.addEventListener("click", swim);
shareButton.addEventListener("click", toggleShare);
soundToggle.addEventListener("click", toggleSound);
seasonButton.addEventListener("click", (event) => {
  event.stopPropagation();
  setSeasonMenu(seasonMenu.hidden);
});
seasonMenu.addEventListener("click", (event) => {
  event.stopPropagation();
  const option = event.target.closest("[data-season]");
  if (!option) return;
  applySeason(option.dataset.season, true);
  setSeasonMenu(false);
});
document.addEventListener("click", () => setSeasonMenu(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") setSeasonMenu(false);
});

costumeButton.addEventListener("click", () => {
  setCostumePanel(costumePanel.hidden);
});
costumeClose.addEventListener("click", () => {
  setCostumePanel(false);
  costumeButton.focus();
});
document.querySelectorAll("[data-coat]").forEach((option) => {
  option.addEventListener("click", () => applyCoat(option.dataset.coat, true));
});
document.querySelectorAll("[data-hat]").forEach((option) => {
  option.addEventListener("click", () => applyHat(option.dataset.hat, true));
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !costumePanel.hidden) {
    setCostumePanel(false);
    costumeButton.focus();
  }
});

canvas.addEventListener("click", pet);

let pointerDown = false;
let pointerX = 0;
let targetRotation = 0;

canvas.addEventListener("pointerdown", (event) => {
  pointerDown = true;
  pointerX = event.clientX;
  canvas.setPointerCapture(event.pointerId);
});

canvas.addEventListener("pointermove", (event) => {
  if (!pointerDown) return;
  const movement = event.clientX - pointerX;
  pointerX = event.clientX;
  targetRotation += movement * 0.006;
});

canvas.addEventListener("pointerup", () => {
  pointerDown = false;
});

const updateClock = () => {
  const now = new Date();
  document.querySelector("#clock").textContent = now.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit"
  });
};

const resize = () => {
  const width = sceneWrap.clientWidth;
  const height = sceneWrap.clientHeight;
  const aspect = width / height;
  const viewHeight = 9;
  camera.left = (-viewHeight * aspect) / 2;
  camera.right = (viewHeight * aspect) / 2;
  camera.top = viewHeight / 2;
  camera.bottom = -viewHeight / 2;
  camera.updateProjectionMatrix();
  const renderScale = Math.min(window.devicePixelRatio || 1, 2) * 0.8;
  renderer.setSize(Math.max(1, Math.floor(width * renderScale)), Math.max(1, Math.floor(height * renderScale)), false);
  fallerMaterial.size = Math.max(3, Math.round((fallerMaterial.userData.size ?? 5) * renderScale));
  placeCenterpieces();
};

const syncViewport = () => {
  const viewportHeight = window.visualViewport?.height ?? window.innerHeight;
  const mobileDevice = /Android|iPad|iPhone|iPod/i.test(navigator.userAgent) ||
    window.matchMedia("(pointer: coarse)").matches;
  const mobileLayout = mobileDevice &&
    (window.innerWidth <= 1024 || window.innerHeight <= 600);
  document.documentElement.style.setProperty("--app-height", `${Math.round(viewportHeight)}px`);
  document.body.classList.toggle("mobile-layout", mobileLayout);
  resize();
};

new ResizeObserver(resize).observe(sceneWrap);
window.addEventListener("resize", syncViewport);
window.addEventListener("orientationchange", syncViewport);
window.visualViewport?.addEventListener("resize", syncViewport);

let previousTime = performance.now();

const animate = (time) => {
  const delta = Math.min((time - previousTime) / 1000, 0.1);
  previousTime = time;
  const seconds = time / 1000;
  state.elapsedCare += delta;
  state.elapsedDay += delta;

  oceanMaterial.uniforms.time.value = seconds;
  world.rotation.y += (targetRotation - world.rotation.y) * 0.045;

  foamLines.forEach((line, lineIndex) => {
    const positions = line.geometry.attributes.position;
    for (let index = 0; index < positions.count; index += 1) {
      positions.setY(index, -0.84 + Math.sin(index * 0.65 + seconds * 1.9 + line.userData.phase) * 0.08);
    }
    positions.needsUpdate = true;
    line.position.x = Math.sin(seconds * 0.35 + lineIndex) * 0.8;
  });

  swimmers.forEach((swimmer, index) => {
    swimmer.position.x += delta * (0.5 + index * 0.11);
    if (swimmer.position.x > 9) swimmer.position.x = -10;
    swimmer.position.y = -0.72 + Math.sin(seconds * 1.5 + index * 1.7) * 0.22;
    swimmer.rotation.z = Math.sin(seconds * 2.1 + index) * 0.08;
    const stroke = Math.sin(seconds * 3.2 + index * 1.3);
    swimmer.userData.flipper.rotation.z = 0.72 + stroke * 0.38;
    swimmer.userData.farFlipper.rotation.z = -0.72 - stroke * 0.3;
    swimmer.userData.tailLeft.rotation.z = 1.16 + stroke * 0.2;
    swimmer.userData.tailRight.rotation.z = 1.16 - stroke * 0.2;
  });

  updateGuests(seconds);
  updateSeason(seconds, delta);
  propellerBlades.rotation.y += delta * 14;
  santaTip.rotation.x = Math.sin(seconds * 2.4) * 0.12;

  const breathing = Math.sin(seconds * 2.2) * 0.025;
  body.scale.y = 0.72 + breathing;
  sealRoot.position.y = 0.56 + Math.sin(seconds * 1.5) * 0.015;

  if (state.action === "swim") {
    const elapsed = time - state.actionStarted;
    const progress = Math.min(elapsed / state.swimDuration, 1);
    const swimRadius = Math.min(2.8, (camera.right - camera.left) * 0.28);
    const swimScale = Math.min(0.76, 0.55 + swimRadius * 0.06);
    const swimHeading = -0.2 - Math.atan2(sealSwimRight.z, sealSwimRight.x);
    if (progress < 0.18) {
      const stage = progress / 0.18;
      const ease = stage * stage * (3 - 2 * stage);
      sealRoot.position.set(
        sealRestPosition.x + (sealSwimCenter.x - sealRestPosition.x) * ease,
        sealRestPosition.y + (sealSwimCenter.y - sealRestPosition.y) * ease + Math.sin(stage * Math.PI) * 1.35,
        sealRestPosition.z + (sealSwimCenter.z - sealRestPosition.z) * ease
      );
      sealRoot.rotation.set(0, -0.2 + (swimHeading + 0.2) * ease, -Math.sin(stage * Math.PI) * 0.34);
      sealRoot.scale.setScalar(1 + (swimScale - 1) * ease);
    } else if (progress < 0.8) {
      const stage = (progress - 0.18) / 0.62;
      const angle = stage * Math.PI * 2;
      const offset = swimRadius * Math.sin(angle);
      const direction = swimRadius * Math.cos(angle);
      const directionX = sealSwimRight.x * direction;
      const directionZ = sealSwimRight.z * direction;
      sealRoot.position.set(
        sealSwimCenter.x + sealSwimRight.x * offset,
        sealSwimCenter.y + Math.sin(angle * 2) * 0.08,
        sealSwimCenter.z + sealSwimRight.z * offset
      );
      sealRoot.rotation.set(
        0,
        -0.2 - Math.atan2(directionZ, directionX),
        Math.sin(angle * 2) * 0.08
      );
      sealRoot.scale.setScalar(swimScale);
    } else {
      const stage = (progress - 0.8) / 0.2;
      const ease = stage * stage * (3 - 2 * stage);
      sealRoot.position.set(
        sealSwimCenter.x + (sealRestPosition.x - sealSwimCenter.x) * ease,
        sealSwimCenter.y + (sealRestPosition.y - sealSwimCenter.y) * ease + Math.sin(stage * Math.PI) * 1.35,
        sealSwimCenter.z + (sealRestPosition.z - sealSwimCenter.z) * ease
      );
      sealRoot.rotation.set(0, swimHeading + (-0.2 - swimHeading) * ease, -Math.sin(stage * Math.PI) * 0.38);
      sealRoot.scale.setScalar(swimScale + ease * (1 - swimScale));
    }
    const stroke = Math.sin(elapsed * 0.018);
    headPivot.rotation.z = Math.sin(elapsed * 0.012) * 0.1;
    frontFlipper.rotation.z = 1.02 + stroke * 0.72;
    farFlipper.rotation.z = -0.92 - stroke * 0.62;
    tailLeft.rotation.z = 1.15 + stroke * 0.38;
    tailRight.rotation.z = 1.15 - stroke * 0.38;
  } else if (state.action === "feed") {
    const progress = Math.min((time - state.actionStarted) / 1350, 1);
    const approach = progress * progress * (3 - 2 * progress);
    const mouthRise = Math.sin(Math.min(progress / 0.35, 1) * Math.PI * 0.5);
    const mouthClose = progress < 0.9 ? 1 : Math.max(0, 1 - (progress - 0.9) / 0.1);
    const mouthOpen = mouthRise * mouthClose;
    const eaten = Math.max(0, (progress - 0.88) / 0.12);
    headPivot.rotation.z = Math.sin(progress * Math.PI) * 0.08;
    jawPivot.rotation.z = -mouthOpen * 0.48;
    mouthInterior.scale.y = 0.28 + mouthOpen * 1.35;
    world.updateMatrixWorld(true);
    mouthInterior.getWorldPosition(fishTarget);
    world.worldToLocal(fishTarget);
    fishGroup.position.lerpVectors(fishStart, fishTarget, approach);
    fishGroup.position.y += Math.sin(progress * Math.PI) * 0.35;
    fishGroup.rotation.z = Math.sin(progress * 28) * 0.18;
    fishGroup.scale.setScalar(Math.max(0.02, 1 - eaten));
  } else if (state.action === "pet") {
    headPivot.rotation.z = Math.sin((time - state.actionStarted) * 0.024) * 0.25;
    frontFlipper.rotation.z = 1.02 + Math.sin((time - state.actionStarted) * 0.03) * 0.5;
  } else if (state.sleeping) {
    headPivot.rotation.z += (-0.42 - headPivot.rotation.z) * 0.06;
    headPivot.position.y = 1.02 + Math.sin(seconds * 1.2) * 0.03;
    leftEye.scale.y = 0.12;
    farEye.scale.y = 0.12;
    eyeGlint.visible = false;
    farEyeGlint.visible = false;
  } else {
    headPivot.rotation.z *= 0.9;
    headPivot.position.y += (1.02 - headPivot.position.y) * 0.08;
    frontFlipper.rotation.z += (1.02 - frontFlipper.rotation.z) * 0.08;
    leftEye.scale.y += (1 - leftEye.scale.y) * 0.14;
    farEye.scale.y += (1 - farEye.scale.y) * 0.14;
    eyeGlint.visible = true;
    farEyeGlint.visible = true;
  }

  if (state.action !== "feed") {
    jawPivot.rotation.z *= 0.82;
    mouthInterior.scale.y += (0.28 - mouthInterior.scale.y) * 0.18;
  }

  const kickElapsed = seconds - state.shareKickStarted;
  if (kickElapsed >= 0 && kickElapsed < 0.58 && state.action !== "swim") {
    const kick = Math.sin((kickElapsed / 0.58) * Math.PI);
    frontFlipper.rotation.z = 1.02 + kick * 1.62;
    headPivot.rotation.z = -kick * 0.18;
  }

  if (
    !state.ambientEvent &&
    !state.sharing &&
    guestAnimals.every((guest) => guest.userData.phase === "away") &&
    seconds >= state.nextAmbientAt &&
    state.action === "idle" &&
    !state.sleeping
  ) {
    startAmbientEvent(seconds);
  }

  if (state.ambientEvent) {
    const ambientElapsed = seconds - state.ambientStarted;
    let ambientDuration = 4;

    if (state.ambientEvent === "climb") {
      ambientDuration = 4.4;
      if (ambientElapsed < 1.6) {
        const swimProgress = Math.min(ambientElapsed / 1.6, 1);
        const swimEase = swimProgress * swimProgress * (3 - 2 * swimProgress);
        visitorSeal.position.lerpVectors(visitorStart, visitorEdge, swimEase);
        visitorSeal.position.y += Math.sin(seconds * 5) * 0.035;
        visitorSeal.rotation.z = Math.sin(swimProgress * Math.PI * 2) * 0.025;
      } else if (ambientElapsed < 2.35) {
        const climbProgress = Math.min((ambientElapsed - 1.6) / 0.75, 1);
        const climbEase = climbProgress * climbProgress * (3 - 2 * climbProgress);
        visitorSeal.position.lerpVectors(visitorEdge, visitorRim, climbEase);
        visitorSeal.position.y += Math.sin(climbProgress * Math.PI) * 0.1;
        visitorSeal.rotation.z = Math.sin(climbProgress * Math.PI) * 0.16;
      } else if (ambientElapsed < 3) {
        const crawlProgress = Math.min((ambientElapsed - 2.35) / 0.65, 1);
        const crawlEase = crawlProgress * crawlProgress * (3 - 2 * crawlProgress);
        visitorSeal.position.lerpVectors(visitorRim, visitorRock, crawlEase);
        const surface = rockSurfaceHeight(visitorSeal.position.x, visitorSeal.position.z);
        if (surface !== null) visitorSeal.position.y = surface + 0.32;
        visitorSeal.position.y += Math.sin(crawlProgress * Math.PI) * 0.04;
        visitorSeal.rotation.z *= 0.8;
      } else {
        const exitElapsed = ambientElapsed - 3;
        visitorSeal.position.copy(visitorRock).addScaledVector(visitorExitVelocity, exitElapsed);
        visitorSeal.position.y -= 4.9 * exitElapsed * exitElapsed;
        visitorSeal.rotation.z = -exitElapsed * 3.2;
        const kickProgress = Math.min(exitElapsed / 0.6, 1);
        frontFlipper.rotation.z = 1.02 + Math.sin(kickProgress * Math.PI) * 1.65;
        if (exitElapsed > 0.3 && visitorSeal.position.y < -0.72) visitorSeal.visible = false;
      }
    }

    if (state.ambientEvent === "poop") {
      ambientDuration = 6;
      const dropProgress = Math.min(ambientElapsed / 0.85, 1);
      poopGroup.position.set(-1.35, 1.28 - dropProgress * 0.58, -0.28);
      tailLeft.rotation.z = 1.15 + Math.sin(ambientElapsed * 9) * 0.22;
      tailRight.rotation.z = 1.15 - Math.sin(ambientElapsed * 9) * 0.22;
      poopGroup.children.slice(3).forEach((wisp, index) => {
        wisp.position.y = 0.54 + Math.sin(ambientElapsed * 2.4 + wisp.userData.phase) * 0.12;
        wisp.scale.y = 0.8 + Math.sin(ambientElapsed * 2 + index) * 0.22;
      });
    }

    if (state.ambientEvent === "burp") {
      ambientDuration = 3.4;
      const burpProgress = Math.min(ambientElapsed / ambientDuration, 1);
      world.updateMatrixWorld(true);
      mouthInterior.getWorldPosition(burpTarget);
      world.worldToLocal(burpTarget);
      burpCloud.position.copy(burpTarget);
      burpCloud.position.x += burpProgress * 1.45;
      burpCloud.position.y += Math.sin(burpProgress * Math.PI) * 0.45;
      burpCloud.scale.setScalar(0.35 + burpProgress * 1.25);
      burpCloud.rotation.z = Math.sin(ambientElapsed * 3) * 0.15;
      if (state.action !== "feed") {
        const burpOpen = Math.sin(Math.min(ambientElapsed / 1.25, 1) * Math.PI);
        jawPivot.rotation.z = -burpOpen * 0.45;
        mouthInterior.scale.y = 0.28 + burpOpen * 1.25;
      }
    }

    if (ambientElapsed >= ambientDuration) finishAmbientEvent(seconds);
  }

  if (state.elapsedCare >= 1) {
    state.elapsedCare = 0;
    state.food = clamp(state.food - 0.18);
    if (state.sleeping) {
      state.sleep = clamp(state.sleep + 0.9);
      state.happy = clamp(state.happy + 0.08);
    } else {
      state.sleep = clamp(state.sleep - 0.1);
      state.happy = clamp(state.happy - (state.food < 25 ? 0.22 : 0.08));
    }
    if (state.food < 20 && !state.sleeping) setSpeech("MY TUMMY SOUNDS LIKE A STORM...");
    if (state.sleep < 18 && !state.sleeping) setSpeech("I NEED A ROCK NAP.");
    updateBars();
  }

  if (state.elapsedDay >= 60) {
    state.elapsedDay -= 60;
    state.day += 1;
    localStorage.setItem("seagotchi-day", String(state.day));
    updateDay();
    setSpeech("NEW DAY! AE AE AU AE AU AU!");
    playSealSound("song");
  }

  renderer.render(scene, camera);
  requestAnimationFrame(animate);
};

updateBars();
updateSize();
updateClock();
updateDay();
updateSoundToggle();
updateShareButton();
applyCoat(state.coat);
applyHat(state.hat);
placeSeasonDecor();
measureDecor();
applySeason(state.season);
window.setInterval(updateClock, 30000);
syncViewport();
requestAnimationFrame(animate);

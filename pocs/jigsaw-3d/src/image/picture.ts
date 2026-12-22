import { config, type Sample } from "../config";

export class PictureError extends Error {}

export type PhotoRef = { readonly kind: "photo"; readonly key: string; readonly name: string; readonly data: string };
export type PictureRef = { readonly kind: "sample"; readonly id: string } | PhotoRef;

type Decoded = { readonly image: HTMLImageElement; readonly name: string; readonly aspect: number };
export type Picture = Decoded & { readonly ref: PictureRef };

const PHOTO_SIDE = 2400;
export const PHOTO_PREFIX = "data:image/jpeg;base64,";

const ACCEPTED = ["image/jpeg", "image/png", "image/webp", "image/gif", "image/avif", "image/bmp"] as const;

export function isPictureFile(file: File): boolean {
  return ACCEPTED.some((t) => t === file.type);
}

function decode(url: string, name: string): Promise<Decoded> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.decoding = "async";
    image.onload = () => {
      if (image.naturalWidth < 16 || image.naturalHeight < 16) reject(new PictureError(`${name} is too small to cut`));
      else resolve({ image, name, aspect: image.naturalWidth / image.naturalHeight });
    };
    image.onerror = () => reject(new PictureError(`${name} could not be read as a picture`));
    image.src = url;
  });
}

function toJpeg(image: HTMLImageElement): string {
  const scale = Math.min(1, PHOTO_SIDE / Math.max(image.naturalWidth, image.naturalHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(image.naturalWidth * scale);
  canvas.height = Math.round(image.naturalHeight * scale);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new PictureError("this browser cannot draw pictures");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.86);
}

export async function loadPictureFile(file: File): Promise<Picture> {
  if (!isPictureFile(file)) throw new PictureError(`${file.name} is not a picture (jpg, png, webp, gif, avif)`);
  const url = URL.createObjectURL(file);
  try {
    const { image } = await decode(url, file.name);
    return await loadPicture({ kind: "photo", key: crypto.randomUUID(), name: file.name, data: toJpeg(image) });
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function loadSample(sample: Sample): Promise<Picture> {
  return { ...(await decode(sample.url, sample.title)), ref: { kind: "sample", id: sample.id } };
}

export async function loadPicture(ref: PictureRef): Promise<Picture> {
  if (ref.kind === "photo") return { ...(await decode(ref.data, ref.name)), ref };
  const sample = config.samples.find((s) => s.id === ref.id);
  if (!sample) throw new PictureError(`unknown sample ${ref.id}`);
  return loadSample(sample);
}

export type Crop = { readonly sx: number; readonly sy: number; readonly sw: number; readonly sh: number };

export function centerCrop(width: number, height: number, aspect: number): Crop {
  const imageAspect = width / height;
  if (imageAspect > aspect) {
    const sw = height * aspect;
    return { sx: (width - sw) / 2, sy: 0, sw, sh: height };
  }
  const sh = width / aspect;
  return { sx: 0, sy: (height - sh) / 2, sw: width, sh };
}

export function cropToCanvas(picture: Picture, aspect: number, maxSide: number): HTMLCanvasElement {
  const crop = centerCrop(picture.image.naturalWidth, picture.image.naturalHeight, aspect);
  const scale = Math.min(1, maxSide / Math.max(crop.sw, crop.sh));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(crop.sw * scale);
  canvas.height = Math.round(crop.sh * scale);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new PictureError("this browser cannot draw pictures");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(picture.image, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, canvas.width, canvas.height);
  return canvas;
}

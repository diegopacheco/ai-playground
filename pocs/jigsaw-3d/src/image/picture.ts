export class PictureError extends Error {}

export type Picture = { readonly image: HTMLImageElement; readonly name: string; readonly aspect: number };

const ACCEPTED = ["image/jpeg", "image/png", "image/webp", "image/gif", "image/avif", "image/bmp"] as const;

export function isPictureFile(file: File): boolean {
  return ACCEPTED.some((t) => t === file.type);
}

function decode(url: string, name: string): Promise<Picture> {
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

export function loadPictureFile(file: File): Promise<Picture> {
  if (!isPictureFile(file)) return Promise.reject(new PictureError(`${file.name} is not a picture (jpg, png, webp, gif, avif)`));
  return decode(URL.createObjectURL(file), file.name);
}

export function loadPictureUrl(url: string, name: string): Promise<Picture> {
  return decode(url, name);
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

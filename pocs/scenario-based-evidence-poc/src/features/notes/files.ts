import { config } from "../../config.ts";
import type { ExportFile } from "./exporting.ts";
import type { NoteImage } from "./types.ts";

export class ImageError extends Error {}

function readDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new ImageError(`${file.name} could not be read.`));
    reader.readAsDataURL(file);
  });
}

export async function readImage(file: File): Promise<NoteImage> {
  if (!file.type.startsWith("image/")) throw new ImageError(`${file.name} is not an image.`);
  if (file.size > config.maxImageBytes) throw new ImageError(`${file.name} is larger than 10 MB.`);
  return { id: crypto.randomUUID(), name: file.name, dataUrl: await readDataUrl(file) };
}

export function download(file: ExportFile): void {
  const url = URL.createObjectURL(new Blob([file.content], { type: file.type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = file.name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

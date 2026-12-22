import { expect, test } from "@playwright/test";
import { openApp, snapshot, waitPhase } from "./helpers";

test("a photo taken with the camera becomes the puzzle and the camera is switched off", async ({ page }) => {
  await page.addInitScript(() => {
    const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    const tracks: MediaStreamTrack[] = [];
    Object.assign(window, { cameraTracks: tracks });
    navigator.mediaDevices.getUserMedia = async (c) => {
      const stream = await real(c);
      tracks.push(...stream.getTracks());
      return stream;
    };
  });
  await openApp(page);
  await page.getByTestId("camera").click();
  await page.getByTestId("camera-take").click();
  await expect(page.getByTestId("camera-shot")).toBeVisible();
  await page.getByTestId("camera-retake").click();
  await page.getByTestId("camera-take").click();
  await page.getByTestId("camera-use").click();
  await expect.poll(async () => (await snapshot(page)).pictureName).toBe("Camera photo");
  await waitPhase(page, "playing");
  await expect(page.getByTestId("camera-dialog")).toHaveCount(0);
  const states = await page.evaluate(() => (window as unknown as { cameraTracks: MediaStreamTrack[] }).cameraTracks.map((t) => t.readyState));
  expect(states.length).toBeGreaterThan(0);
  expect(states.every((s) => s === "ended")).toBe(true);
});

test("a blocked camera explains itself and offers a photo from the device", async ({ page }) => {
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException("no", "NotAllowedError"));
  });
  await openApp(page);
  await page.getByTestId("camera").click();
  await expect(page.getByRole("alert")).toContainText("The camera is blocked");
  await expect(page.getByRole("button", { name: "Use a photo" })).toBeVisible();
});

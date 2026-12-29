import { config } from "../../config.ts";

const channel = new BroadcastChannel(config.appName);

export function announceChange(): void {
  channel.postMessage("changed");
}

export function onOtherTabChange(listener: () => void): void {
  channel.onmessage = listener;
}

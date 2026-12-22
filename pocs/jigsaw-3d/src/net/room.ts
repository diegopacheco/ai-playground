import { config } from "../config";
import { logger } from "../logger";
import type { Message } from "./messages";

export type RoomEvents = {
  readonly onJoin: (peer: string) => void;
  readonly onLeave: (peer: string) => void;
  readonly onMessage: (message: unknown, peer: string) => void;
  readonly onTrouble: (text: string) => void;
};

export type RoomLink = {
  readonly me: string;
  readonly send: (message: Message, peer?: string) => void;
  readonly leave: () => void;
};

export type OpenRoom = (room: string, events: RoomEvents) => Promise<RoomLink>;

const MAX_MESSAGE_BYTES = 12 * 1024 * 1024;

export const openRoom: OpenRoom = async (id, events) => {
  if (!window.isSecureContext) throw new Error("Playing together needs an https link");
  const { joinRoom } = await import("trystero");
  const room = joinRoom({ appId: config.appName, identity: "none", maxReceiveBytes: MAX_MESSAGE_BYTES }, id);
  const wire = room.makeAction<string>("table");
  wire.onMessage((data, { peerId }) => {
    try {
      events.onMessage(JSON.parse(data), peerId);
    } catch (e) {
      logger.warn("message refused", { message: String(e) });
    }
  });
  room.onPeerJoin(({ peerId }) => events.onJoin(peerId));
  room.onPeerLeave(({ peerId }) => events.onLeave(peerId));
  room.onError((error) => {
    logger.warn("room trouble", { code: error.code, message: error.message });
    if (error.code === "relay-failed") events.onTrouble("Could not reach the meeting point. Check your internet connection.");
    if (error.code === "peer-connect-failed") events.onTrouble("A player could not connect. One of the networks blocks direct connections.");
  });
  const { peerId } = await room.getSelf();
  return {
    me: peerId,
    send: (message, peer) => {
      wire.send(JSON.stringify(message), peer === undefined ? {} : { target: peer }).catch((e: unknown) => logger.warn("send failed", { type: message.type, message: String(e) }));
    },
    leave: () => void room.leave(),
  };
};

export function newRoomId(): string {
  return [...crypto.getRandomValues(new Uint8Array(12))].map((b) => (b % 36).toString(36)).join("");
}

export function roomFromHash(hash: string): string {
  return /^#room=([a-z0-9]{6,40})$/.exec(hash)?.[1] ?? "";
}

export function roomLink(room: string): string {
  return `${window.location.origin}${window.location.pathname}#room=${room}`;
}

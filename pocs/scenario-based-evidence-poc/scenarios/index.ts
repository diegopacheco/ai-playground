import { s01ReloadKeepsNote } from "./s01-reload-keeps-note.ts";
import { s02SwitchNotes } from "./s02-switch-notes.ts";
import { s03NewNoteReadyToType } from "./s03-new-note-ready-to-type.ts";
import { s04DoubleClickNewNote } from "./s04-double-click-new-note.ts";
import { s05NewNoteWhileSearching } from "./s05-new-note-while-searching.ts";
import { s06DeleteAndUndo } from "./s06-delete-and-undo.ts";
import { s07SearchAccents } from "./s07-search-accents.ts";
import { s08SearchSymbols } from "./s08-search-symbols.ts";
import { s09ListSnippet } from "./s09-list-snippet.ts";
import { s10ImageGoesToEnd } from "./s10-image-goes-to-end.ts";
import { s11MixedDrop } from "./s11-mixed-drop.ts";
import { s12RemoveOneOfTwo } from "./s12-remove-one-of-two.ts";
import { s13LargePhotoTyping } from "./s13-large-photo-typing.ts";
import { s14PasteTextWithPicture } from "./s14-paste-text-with-picture.ts";
import { s15HtmlIsText } from "./s15-html-is-text.ts";
import { s16MathInPreview } from "./s16-math-in-preview.ts";
import { s17LinkWithParentheses } from "./s17-link-with-parentheses.ts";
import { s18NumberedListContinues } from "./s18-numbered-list-continues.ts";
import { s19NestedList } from "./s19-nested-list.ts";
import { s20LongLinkFits } from "./s20-long-link-fits.ts";
import { s21ExportHtml } from "./s21-export-html.ts";
import { s22ExportLongEmojiTitle } from "./s22-export-long-emoji-title.ts";
import { s23BackupDate } from "./s23-backup-date.ts";
import { s24BackupRoundTrip } from "./s24-backup-round-trip.ts";
import { s25ImportWrongFile } from "./s25-import-wrong-file.ts";
import { s26ImportUpdatesOpenNote } from "./s26-import-updates-open-note.ts";
import { s27TwoTabs } from "./s27-two-tabs.ts";
import { s28Phone } from "./s28-phone.ts";
import { s29PhoneListFits } from "./s29-phone-list-fits.ts";
import { s30ListUnderTask } from "./s30-list-under-task.ts";
import type { Scenario } from "./scenario.ts";

export const scenarios: readonly Scenario[] = [
  s01ReloadKeepsNote,
  s02SwitchNotes,
  s03NewNoteReadyToType,
  s04DoubleClickNewNote,
  s05NewNoteWhileSearching,
  s06DeleteAndUndo,
  s07SearchAccents,
  s08SearchSymbols,
  s09ListSnippet,
  s10ImageGoesToEnd,
  s11MixedDrop,
  s12RemoveOneOfTwo,
  s13LargePhotoTyping,
  s14PasteTextWithPicture,
  s15HtmlIsText,
  s16MathInPreview,
  s17LinkWithParentheses,
  s18NumberedListContinues,
  s19NestedList,
  s20LongLinkFits,
  s21ExportHtml,
  s22ExportLongEmojiTitle,
  s23BackupDate,
  s24BackupRoundTrip,
  s25ImportWrongFile,
  s26ImportUpdatesOpenNote,
  s27TwoTabs,
  s28Phone,
  s29PhoneListFits,
  s30ListUnderTask,
];

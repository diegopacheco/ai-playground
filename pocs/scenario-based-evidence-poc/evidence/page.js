const closeDialog = (dialog) => {
  dialog.querySelector("video")?.pause();
  dialog.close();
};

document.addEventListener("click", (event) => {
  const opener = event.target.closest("[data-open]");
  if (opener) {
    const dialog = document.getElementById(opener.dataset.open);
    dialog.showModal();
    dialog.querySelector("video")?.play();
    return;
  }
  const dialog = event.target.closest("dialog");
  if (dialog && (event.target === dialog || event.target.closest("[data-close]"))) closeDialog(dialog);

  const filter = event.target.closest("[data-filter]");
  if (!filter) return;
  for (const button of document.querySelectorAll("[data-filter]")) button.setAttribute("aria-pressed", String(button === filter));
  for (const bug of document.querySelectorAll(".bug")) bug.hidden = filter.dataset.filter !== "All" && bug.dataset.kind !== filter.dataset.filter;
});

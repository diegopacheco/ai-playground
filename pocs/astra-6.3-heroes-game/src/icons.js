const art = {
  gold: `<path fill="#b26a11" d="M6 5h12v2h3v12h-3v2H6v-2H3V7h3z"/><path fill="#ffca25" d="M6 3h12v2h3v11h-3v2H6v-2H3V5h3z"/><path fill="#fff886" d="M6 3h12v2H7v2H5v6H3V5h3z"/><path fill="#e59717" d="M9 6h7v2h2v6h-2v2H8v-2H6V8h3z"/><path fill="#ffec58" d="M10 8h4v6h-4z"/>`,
  ore: `<path fill="#62617a" d="M1 15h2v-4h3V7h4V4h7v3h3v5h2v7H3v-2H1z"/><path fill="#acb0c6" d="M3 15v-4h3V7h4V4h7v3h-3v3h-4v5zM13 16v-4h6v-2h1v6z"/><path fill="#eef4ff" d="M6 11V7h4V4h6v2h-4v3H9v2z"/>`,
  sun: `<path fill="#ffc627" d="M11 0h2v4h-2zM11 20h2v4h-2zM0 11h4v2H0zM20 11h4v2h-4zM3 3h3v3H3zM18 3h3v3h-3zM3 18h3v3H3zM18 18h3v3h-3zM9 5h6v2h2v2h2v6h-2v2h-2v2H9v-2H7v-2H5V9h2V7h2z"/><path fill="#fff89a" d="M9 7h6v2H9v5H7V9h2z"/>`,
  gear: `<path fill-rule="evenodd" d="M9 1h6v4h3V3h3v5h-2v2h4v5h-4v2h2v4h-4v-2h-2v4H9v-4H7v2H3v-4h2v-2H1v-5h4V8H3V3h4v2h2zM9 9v6h6V9z"/>`,
  sound: `<path d="M2 9h5V7h2V5h3v15H9v-2H7v-2H2zM15 8h2v2h2v5h-2v2h-2v-3h2v-3h-2zM19 4h2v3h2v11h-2v3h-2v-4h2V8h-2z"/>`,
  mute: `<path d="M2 9h5V7h2V5h3v15H9v-2H7v-2H2zM15 9h2v2h3V9h2v3h-2v2h2v3h-2v-2h-3v2h-2v-3h2v-2h-2z"/>`,
  focus: `<path d="M2 2h7v3H5v4H2zM15 2h7v7h-3V5h-4zM2 15h3v4h4v3H2zM15 19h4v-4h3v7h-7zM9 9h6v6H9z"/>`,
  time: `<path fill="#deeeff" d="M6 4h12v5h-2v2h-2v2h2v2h2v5H6v-5h2v-2h2v-2H8V9H6z"/><path fill="#e69720" d="M5 2h14v2H5zm0 18h14v2H5zM8 7h8v2h-2v2h-4V9H8zM8 17h2v-2h4v2h2v3H8z"/><path d="M4 1h16v2H4zm0 18h16v2H4z"/>`,
  castle: `<path fill="#604025" d="M1 22V8h6v3h1V5h3V1h2v4h3v6h1V8h6v14z"/><path fill="#eae2c7" d="M2 21V10h4v4h3V8h6v6h3v-4h4v11h-7v-5H9v5z"/><path fill="#9c9692" d="M5 21V10h2v11zm8-8V8h2v5zm7 8V10h2v11z"/><path fill="#376ad2" d="M1 9V7h2V4h2v3h2v2zm16 0V7h2V4h2v3h2v2zM8 7V5h2V3h4v2h2v2z"/><path fill="#c33f1a" d="M12 0h6v3h-6z"/>`,
  book: `<path fill="#542716" d="M2 4h3V2h16v18h-2v2H2z"/><path fill="#f7d68e" d="M4 17h15v3H4z"/><path fill="#9e2718" d="M3 5h3V3h14v14H3z"/><path fill="#cd4631" d="M7 4h12v11H7z"/><path fill="#ffda60" d="M5 4h1v12H5zM12 6h2v3h2v2h-2v2h-2v-2h-2V9h2z"/>`,
  scroll: `<path fill="#673815" d="M5 1h16v2h2v5h-4v11h-2v3H2v-2H0v-5h4V3h1z"/><path fill="#ffe4a3" d="M6 3h12v2h-1v13H6z"/><path fill="#c38743" d="M2 16h12v3h2v1H3v-1H2zM19 3h2v4h-2z"/><path fill="#915320" d="M8 6h7v1H8zM8 9h6v1H8zM8 12h4v1H8z"/><path fill="#c5321d" d="M13 12h5v5h-5z"/>`,
}
export const icon = (name) =>
  `<svg viewBox="0 0 24 24" aria-hidden="true" fill="currentColor" shape-rendering="crispEdges">${art[name]}</svg>`
export const sprite = (n) => `<i class="sprite s${n}"></i>`
export const goods = [icon('gold'), sprite(4), icon('ore'), sprite(5)]

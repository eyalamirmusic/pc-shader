const displayArt = `<svg class="art" aria-label="GPU-PC" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 320 240" shape-rendering="crispEdges">
  <defs>
    <linearGradient id="sky" x2="0" y2="1">
      <stop stop-color="#111035"/><stop offset=".34" stop-color="#49379b"/><stop offset=".63" stop-color="#b850ad"/><stop offset=".84" stop-color="#fd8079"/><stop offset="1" stop-color="#ffbe6d"/>
    </linearGradient>
    <linearGradient id="sea" x2="0" y2="1">
      <stop stop-color="#fa837f"/><stop offset=".23" stop-color="#a94da2"/><stop offset=".55" stop-color="#513a97"/><stop offset="1" stop-color="#171548"/>
    </linearGradient>
    <linearGradient id="sun" x2="0" y2="1">
      <stop stop-color="#fff9b1"/><stop offset=".6" stop-color="#ffbf59"/><stop offset="1" stop-color="#ff6969"/>
    </linearGradient>
    <linearGradient id="letters" x2="0" y2="1">
      <stop stop-color="#fff"/><stop offset=".51" stop-color="#fff"/><stop offset=".51" stop-color="#ffdec3"/><stop offset="1" stop-color="#ffa98a"/>
    </linearGradient>
    <path id="pine" d="M-1 1v-4h-8v-1h2v-2h2v-2h-3v-1h2v-2h2v-3h-2v-1h2v-3h1v-3h-1v-1h2v-4h1v-5h2v5h1v4h2v1h-1v3h1v3h2v1H4v3h2v2h2v1H5v2h2v2h2v1H1v4Z"/>
    <g id="pines">
      <use xlink:href="#pine" transform="translate(0 4) scale(1.6)"/><use xlink:href="#pine" x="10" y="2"/><use xlink:href="#pine" transform="translate(19 5) scale(1.25)"/><use xlink:href="#pine" transform="translate(28 6) scale(.65)"/>
      <use xlink:href="#pine" transform="translate(35 6) scale(.85)"/><use xlink:href="#pine" transform="translate(42 9) scale(.6)"/>
    </g>
    <path id="star" d="M0-3h1v3h2v1H1v3H0V1h-2V0h2Z"/>
    <path id="title" d="M1 0h5v1H5v1H2v4h2V5H3V3h3v5H1V7H0V1h1ZM7 0h5v1h1v4h-1v1H9v2H7ZM9 2v2h2V2ZM14 0h2v6h2V0h2v7h-1v1h-4V7h-1ZM21 3h4v2h-4ZM26 0h5v1h1v4h-1v1h-3v2h-2ZM28 2v2h2V2ZM34 0h5v2h-4v4h4v2h-5V7h-1V1h1Z" fill-rule="evenodd"/>
    <path id="ridge" d="M0 0h12v5h6v4h9v6h7v4h6v8h7v-3h3v-4h5v-4h6v4h6v5h4v5h5v4h5v5h8v5h12v5h10v4h8v4h8v12H0Z"/>
    <clipPath id="bands"><path d="M120 93h80v31h-80zM120 125h80v4h-80zM120 131h80v3h-80zM120 137h80v3h-80zM120 144h80v2h-80zM120 150h80v1h-80z"/></clipPath>
  </defs>
  <path fill="url(#sky)" d="M0 0h320v159H0z"/>
  <g fill="#cec4ff">
    <path d="M8 27h1v1H8zM22 54h1v1h-1zM31 23h1v1h-1zM55 19h2v1h-2zM52 78h1v1h-1zM80 9h1v1h-1zM81 39h1v1h-1zM100 23h1v1h-1zM121 33h2v1h-2zM124 16h1v1h-1zM169 20h1v1h-1zM180 37h1v1h-1zM195 9h1v1h-1zM214 34h2v1h-2zM222 24h1v1h-1zM263 20h1v1h-1zM267 58h1v1h-1zM275 39h1v1h-1zM302 16h1v1h-1zM300 52h1v1h-1zM309 75h1v1h-1zM260 84h1v1h-1zM41 60h2v1h-2z"/>
    <use xlink:href="#star" x="59" y="45"/><use xlink:href="#star" x="245" y="30"/><use xlink:href="#star" x="144" y="22"/><use xlink:href="#star" x="283" y="70"/><use xlink:href="#star" x="28" y="81"/>
  </g>
  <path fill="#f985ad" d="M0 97h17v-2h11v2h4v2h16v2H0zM52 108h15v-2h19v2h10v1H52zM192 102h33v2h-33zM230 95h20v-2h20v-2h14v2h9v2h27v3h-90zM73 91h13v1H73z"/>
  <circle cx="160" cy="130" r="33" fill="url(#sun)" clip-path="url(#bands)"/>
  <path fill="#f0788c" d="M68 117h48v-2h17v2h17v1H68zM176 111h42v2h-42z"/>
  <g transform="translate(82 47) scale(4)">
    <use xlink:href="#title" fill="#251957" x="1" y="1"/><use xlink:href="#title" fill="url(#letters)"/>
  </g>
  <path fill="#975599" d="M0 131h63v-5h13v-4h7v-4h8v5h8v5h6v6h10v3h14v5h5v4h12v3h22v-4h14v-5h11v-3h6v-6h7v-5h12v4h26v-3h76v33H0z"/>
  <g fill="#60468c"><use xlink:href="#ridge" transform="translate(0 108) scale(1.25 .8)"/><use xlink:href="#ridge" transform="translate(320 98) scale(-1.35 .93)"/></g>
  <path fill="url(#sea)" d="M0 156h320v84H0z"/>
  <path fill="#ffb370" d="M120 157h84v2h-84zM142 161h43v2h-43zM128 165h44v2h-44zM156 169h33v1h-33zM132 172h40v2h-40zM146 177h35v2h-35zM157 182h12v2h-12zM138 186h25v1h-25zM156 190h34v1h-34zM150 196h21v1h-21z"/>
  <path fill="#e974ac" d="M87 162h20v1H87zM78 170h40v2H78zM203 167h36v1h-36zM185 175h33v2h-33zM101 181h28v2h-28zM200 188h31v1h-31zM71 192h60v1H71zM145 201h32v1h-32zM120 205h29v1h-29zM157 213h36v1h-36z"/>
  <g fill="#342769"><use xlink:href="#ridge" transform="translate(0 115) scale(.93 .75)"/><use xlink:href="#ridge" transform="translate(320 106) scale(-.87 .85)"/></g>
  <g fill="#201853">
    <use xlink:href="#pines" transform="translate(0 158) scale(1.18)"/><use xlink:href="#pines" transform="translate(48 169) scale(.6)"/><use xlink:href="#pines" transform="translate(320 147) scale(-1.7 1.6)"/>
    <use xlink:href="#pines" transform="translate(263 165) scale(-.77 .8)"/>
    <path d="M0 147h23v7h23v8h9v5h19v4h16v4H76v3H30v7H0zM320 141h-31v8h-13v7h-14v4h-8v6h-22v5h-18v2h78v9h28z"/>
  </g>
  <g fill="#0e1031">
    <use xlink:href="#pines" transform="translate(4 196) scale(1.6 2.6)"/><use xlink:href="#pines" transform="translate(60 213) scale(.74 1.12)"/>
    <use xlink:href="#pines" transform="translate(318 204) scale(-2 2.5)"/><use xlink:href="#pines" transform="translate(241 216) scale(-.8 .96)"/>
    <path d="M0 182h41v11h14v6h13v9h15v4h13v3h19v7h22v4h21v-3h37v-4h15v-6h12v-4h19v-6h12v-6h22v-8h45v51H0z"/>
  </g>
</svg>`;

const driveArt = id => `<svg xmlns="http://www.w3.org/2000/svg" aria-hidden="true" class="pixel" viewBox="${id === 'hdd' ? 20 : 0} 0 20 20" shape-rendering="crispEdges">
  <path fill="#252729" d="M1 1h15v1h1v1h1v1h1v15H1z"/>
  <path fill="#555a5e" d="M2 2h14v1h1v1h1v13H2z"/>
  <path fill="#24272a" d="M3 2h13v6H3zM2 16h1v1H2zm15 0h1v1h-1z"/>
  <path fill="#ced2d0" d="M5 2h10v5H5z"/>
  <path fill="#232426" d="M11 3h2v3h-2z"/>
  <path fill="#f6eed3" d="M4 10h12v8H4z"/>
  <path fill="#ed592f" d="M4 10h12v2H4z"/>
  <path fill="#a7a89b" d="M6 13h8v1H6zm0 2h6v1H6z"/>
  <path fill="#232629" d="M23 0h14v1h1v18h-1v1H23v-1h-1V1h1z"/>
  <path fill="#808384" d="M23 1h14v17H23z"/>
  <path fill="#e1e0d9" d="M23 1h14v15H23z"/>
  <path fill="#36393e" d="M23 1h1v1h-1zm13 0h1v1h-1zM23 15h1v1h-1zm13 0h1v1h-1zM27 2h6v1h2v2h1v6h-1v2h-2v1h-6v-1h-2v-2h-1V5h1V3h2z"/>
  <path fill="#a0a8ae" d="M28 3h4v1h2v2h1v4h-1v2h-2v1h-4v-1h-2v-2h-1V6h1V4h2z"/>
  <path fill="#eaeceb" d="M28 3h2v5h-5V6h1V4h2zm2 5h5v2h-1v2h-2v1h-2z"/>
  <path fill="#383b3b" d="M29 6h2v1h1v2h-1v1h-2V9h-1V7h1zM25 13h5v1h-4v1h-1z"/>
  <path fill="#e45119" d="M34 10h1v5h-5v-2h2v-1h1v-1h1z"/>
  <path fill="#feb34d" d="M25 18h5v1h-5zm6 0h2v1h-2z"/>
</svg>`;

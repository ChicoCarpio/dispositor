// Generador de páginas sintéticas de Dispositor (F2).
//
// Arma páginas de documento al azar en HTML (1–3 columnas, títulos, párrafos, listas, tablas, figuras con pie,
// índices, bibliografías, notas al pie, encabezado y pie de página), las dibuja con Edge (Playwright) y saca las
// etiquetas EXACTAS del DOM: cada bloque lleva su clase, su caja (la tinta de sus líneas, como en el banco) y su
// orden de lectura. Mismas reglas que `02-guia-anotacion.md`.
//
// Texto: Project Gutenberg en dominio público (textos.json, de preparar_textos.py). Tipografías: OFL y Apache
// (índice de Librarius). Imágenes: dibujadas aquí (gráficos SVG, diagramas, degradados y ruido), sin fotos de terceros.
//
// Uso: node generar_paginas.mjs --n 200 --semilla 1 --salida <carpeta>
// Variables: DISPOSITOR_DATOS (textos.json y salida por defecto), TIPOGRAFIAS (carpeta de tipografías OFL/Apache), PLAYWRIGHT_DESDE (carpeta con playwright-core)
//   --n N          páginas a generar
//   --semilla S    la página k usa la semilla S*1000003 + k (reproducible)
//   --salida DIR   escribe <id>.png y <id>.json (ancho, alto, bloques[{clase, caja, orden}], rasgos)
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(process.env.PLAYWRIGHT_DESDE ? path.resolve(process.env.PLAYWRIGHT_DESDE) + '/' : import.meta.url);
const { chromium } = require('playwright-core');

const DATOS = (process.env.DISPOSITOR_DATOS || 'datos').replace(/\\/g, '/');
const RAIZ_TIPOS = (process.env.TIPOGRAFIAS || DATOS + '/tipografias').replace(/\\/g, '/');
const TEXTOS = DATOS + '/sintetico/textos.json';

// ---------------------------------------------------------------- argumentos
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const N = parseInt(arg('n', '20'), 10);
const SEMILLA = parseInt(arg('semilla', '1'), 10);
const SALIDA = arg('salida', DATOS + '/sintetico/muestra');
const INICIO = parseInt(arg('inicio', '0'), 10);

// ---------------------------------------------------------------- azar
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
let rnd = Math.random;
const chance = (p) => rnd() < p;
const entre = (a, b) => a + rnd() * (b - a);
const entero = (a, b) => Math.floor(entre(a, b + 1));
const elegir = (xs) => xs[Math.floor(rnd() * xs.length)];
const pesos = (pares) => { let t = pares.reduce((a, p) => a + p[1], 0), r = rnd() * t; for (const [v, w] of pares) { if ((r -= w) <= 0) return v; } return pares[0][0]; };
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// ---------------------------------------------------------------- datos
const textos = JSON.parse(fs.readFileSync(TEXTOS, 'utf8'));
const indiceTipos = JSON.parse(fs.readFileSync(RAIZ_TIPOS + '/indice.json', 'utf8'));

// Familias con archivo Regular (y, si hay, Bold, Italic): { nombre, categoria, regular, bold, italic }
const familias = (() => {
  const por = new Map();
  for (const f of indiceTipos) {
    if (f.variable === 'True' || f.variable === true) continue;
    const base = path.basename(f.archivo);
    const reg = por.get(f.familia) || { nombre: f.familia, categoria: f.categoria };
    if (/-Regular\.ttf$/i.test(base) || /^[A-Za-z0-9]+\.ttf$/.test(base)) reg.regular = f.archivo;
    else if (/-Bold\.ttf$/i.test(base)) reg.bold = f.archivo;
    else if (/-Italic\.ttf$/i.test(base)) reg.italic = f.archivo;
    else if (/-BoldItalic\.ttf$/i.test(base)) reg.boldItalic = f.archivo;
    por.set(f.familia, reg);
  }
  return [...por.values()].filter((f) => f.regular);
})();
const SERIF = familias.filter((f) => f.categoria === 'SERIF');
const SANS = familias.filter((f) => f.categoria === 'SANS_SERIF');
const MONO = familias.filter((f) => f.categoria === 'MONOSPACE');
const DISPLAY = familias.filter((f) => ['SERIF', 'SANS_SERIF', 'DISPLAY'].includes(f.categoria));

function cssFuente(alias, fam) {
  const u = (a) => 'file:///' + RAIZ_TIPOS + '/' + a;
  let css = `@font-face{font-family:'${alias}';src:url('${u(fam.regular)}');font-weight:400;font-style:normal}`;
  if (fam.bold) css += `@font-face{font-family:'${alias}';src:url('${u(fam.bold)}');font-weight:700;font-style:normal}`;
  if (fam.italic) css += `@font-face{font-family:'${alias}';src:url('${u(fam.italic)}');font-weight:400;font-style:italic}`;
  if (fam.boldItalic) css += `@font-face{font-family:'${alias}';src:url('${u(fam.boldItalic)}');font-weight:700;font-style:italic}`;
  return css;
}

// ---------------------------------------------------------------- texto
let L;          // pools del idioma de la página
const parrafo = (min = 0, max = 1400) => { for (let i = 0; i < 20; i++) { const p = elegir(L.parrafos); if (p.length >= min && p.length <= max) return p; } return elegir(L.parrafos); };
const frase = (min = 20, max = 110) => { for (let i = 0; i < 20; i++) { const f = elegir(L.frases); if (f.length >= min && f.length <= max) return f; } return elegir(L.frases); };
const sinPunto = (s) => s.replace(/[.,;:]+$/, '');
function palabras(n0, n1) {
  const p = frase(40, 110).replace(/[«»“”"()]/g, '').split(/\s+/);
  const n = Math.min(p.length, entero(n0, n1));
  const ini = entero(0, Math.max(0, p.length - n));
  return sinPunto(p.slice(ini, ini + n).join(' '));
}
const mayus1 = (s) => s.charAt(0).toUpperCase() + s.slice(1);
function textoTitulo(nivel) {
  let t;
  const buenos = L.titulos.filter((x) => x.length >= 8 && !/\d/.test(x));
  t = chance(0.45) && buenos.length ? elegir(buenos) : mayus1(palabras(nivel === 1 ? 2 : 2, nivel === 1 ? 7 : 8));
  if (t === t.toUpperCase() && chance(0.5)) t = mayus1(t.toLowerCase());
  return t;
}
const iniciales = () => elegir('ABCDEFGHIJKLMNOPRSTV'.split('')) + '.';
const apellido = () => { const p = palabras(1, 1).replace(/[^\p{L}-]/gu, ''); return mayus1(p.length > 2 ? p : 'Moreno'); };

// ---------------------------------------------------------------- imágenes (SVG, sin fotos)
const PAL = ['#2b6cb0', '#c05621', '#2f855a', '#b83280', '#6b46c1', '#718096', '#d69e2e', '#2c7a7b', '#9b2c2c'];
function svgGrafico(w, h) {
  const tipo = pesos([['barras', 3], ['lineas', 3], ['dispersion', 2], ['pastel', 1.5], ['diagrama', 2], ['foto', 2.5], ['mapa', 1], ['trazos', 3], ['arbol', 2], ['piramide', 1.5], ['rala', 2]]);
  const c1 = elegir(PAL), c2 = elegir(PAL);
  let s = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">`;
  const fondo = chance(0.25) ? '#f4f4f4' : '#ffffff';
  s += `<rect width="${w}" height="${h}" fill="${fondo}"/>`;
  const m = 34, iw = w - 2 * m, ih = h - 2 * m;
  const ejes = () => {
    let e = `<g stroke="#444" stroke-width="1" fill="none"><path d="M${m} ${m * 0.5}V${h - m}H${w - m * 0.5}"/></g>`;
    for (let i = 1; i <= 4; i++) { const y = h - m - (ih * i) / 4; e += `<path d="M${m} ${y}H${w - m * 0.5}" stroke="#ddd"/><text x="${m - 4}" y="${y + 3}" font-size="9" text-anchor="end" fill="#444" font-family="sans-serif">${i * 20}</text>`; }
    return e;
  };
  if (tipo === 'barras') {
    const k = entero(3, 9), bw = iw / k;
    s += ejes();
    for (let i = 0; i < k; i++) { const v = entre(0.15, 0.95) * ih; s += `<rect x="${m + i * bw + bw * 0.15}" y="${h - m - v}" width="${bw * 0.7}" height="${v}" fill="${i % 2 && chance(0.5) ? c2 : c1}"/>`; if (chance(0.6)) s += `<text x="${m + i * bw + bw / 2}" y="${h - m + 12}" font-size="9" text-anchor="middle" fill="#444" font-family="sans-serif">${String.fromCharCode(65 + i)}</text>`; }
  } else if (tipo === 'lineas') {
    s += ejes();
    for (let j = 0; j < entero(1, 3); j++) { let d = ''; const k = entero(6, 16); for (let i = 0; i < k; i++) d += `${i ? 'L' : 'M'}${m + (iw * i) / (k - 1)} ${h - m - entre(0.1, 0.95) * ih}`; s += `<path d="${d}" fill="none" stroke="${PAL[(j * 3 + 1) % PAL.length]}" stroke-width="2"/>`; }
  } else if (tipo === 'dispersion') {
    s += ejes();
    for (let i = 0; i < entero(20, 80); i++) s += `<circle cx="${m + rnd() * iw}" cy="${h - m - rnd() * ih}" r="${entre(2, 4)}" fill="${c1}" opacity="0.75"/>`;
  } else if (tipo === 'pastel') {
    const cx = w / 2, cy = h / 2, r = Math.min(iw, ih) / 2; let a0 = 0; const k = entero(3, 6);
    for (let i = 0; i < k; i++) { const a1 = a0 + (2 * Math.PI) / k * entre(0.6, 1.4); const aa = Math.min(a1, 2 * Math.PI); const x0 = cx + r * Math.cos(a0), y0 = cy + r * Math.sin(a0), x1 = cx + r * Math.cos(aa), y1 = cy + r * Math.sin(aa); s += `<path d="M${cx} ${cy}L${x0} ${y0}A${r} ${r} 0 ${aa - a0 > Math.PI ? 1 : 0} 1 ${x1} ${y1}Z" fill="${PAL[i % PAL.length]}"/>`; a0 = aa; }
  } else if (tipo === 'diagrama') {
    const k = entero(3, 6);
    for (let i = 0; i < k; i++) { const x = m + (iw / k) * i + 4, y = h / 2 + entre(-ih / 3, ih / 3) - 16; s += `<rect x="${x}" y="${y}" width="${iw / k - 18}" height="32" rx="4" fill="${PAL[i % PAL.length]}" opacity="0.85"/><text x="${x + (iw / k - 18) / 2}" y="${y + 20}" font-size="11" fill="#fff" text-anchor="middle" font-family="sans-serif">${esc(palabras(1, 1).slice(0, 9))}</text>`; if (i) s += `<path d="M${x - 14} ${h / 2}L${x} ${h / 2}" stroke="#333" stroke-width="1.5"/>`; }
  } else if (tipo === 'foto') {                                             // «foto»: degradados y manchas
    const g = `g${entero(0, 99999)}`;
    s += `<defs><linearGradient id="${g}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${elegir(['#3a4a63', '#6b7f5a', '#a07850', '#556', '#789'])}"/><stop offset="1" stop-color="${elegir(['#d8c9a8', '#9fb4c8', '#2b2b2b', '#c9d6a3'])}"/></linearGradient></defs><rect width="${w}" height="${h}" fill="url(#${g})"/>`;
    for (let i = 0; i < entero(8, 40); i++) s += `<ellipse cx="${rnd() * w}" cy="${rnd() * h}" rx="${entre(8, w / 4)}" ry="${entre(8, h / 4)}" fill="${elegir(['#000', '#fff', '#8a6', '#468'])}" opacity="${entre(0.05, 0.3)}"/>`;
    s += `<filter id="n${g}"><feTurbulence baseFrequency="${entre(0.4, 1.2)}" numOctaves="2"/><feColorMatrix type="saturate" values="0"/></filter><rect width="${w}" height="${h}" filter="url(#n${g})" opacity="0.25"/>`;
  } else if (tipo === 'trazos') {                                          // dibujo de línea: contornos sobre blanco, mucho espacio vacío
    for (let i = 0; i < entero(3, 9); i++) {
      const x = m + rnd() * iw * 0.8, y = m + rnd() * ih * 0.8, a = entre(0.1, 0.45);
      const q = rnd();
      if (q < 0.4) s += `<ellipse cx="${x}" cy="${y}" rx="${iw * a / 2}" ry="${ih * a / 2}" fill="none" stroke="#222" stroke-width="${entre(0.8, 2)}"/>`;
      else if (q < 0.7) s += `<rect x="${x}" y="${y}" width="${iw * a}" height="${ih * a}" fill="none" stroke="#222" stroke-width="${entre(0.8, 2)}"/>`;
      else s += `<path d="M${x} ${y}Q${x + iw * a} ${y - ih * a} ${x + iw * a * 1.5} ${y + ih * a}" fill="none" stroke="#222" stroke-width="1.2"/>`;
    }
  } else if (tipo === 'arbol') {                                            // organigrama: cajas con contorno unidas por líneas
    const k = entero(2, 4);
    s += `<rect x="${w / 2 - 34}" y="${m * 0.5}" width="68" height="22" fill="none" stroke="#222"/>`;
    for (let i = 0; i < k; i++) { const x = m + (iw / k) * (i + 0.5); s += `<path d="M${w / 2} ${m * 0.5 + 22}V${h / 2 - 8}H${x}V${h / 2 + 8}" fill="none" stroke="#222"/><rect x="${x - 28}" y="${h / 2 + 8}" width="56" height="20" fill="none" stroke="#222"/>`; if (chance(0.5)) s += `<rect x="${x - 22}" y="${h - m}" width="44" height="16" fill="none" stroke="#222"/><path d="M${x} ${h / 2 + 28}V${h - m}" stroke="#222"/>`; }
  } else if (tipo === 'piramide') {
    const k = entero(3, 5);
    for (let i = 0; i < k; i++) { const y0 = m + (ih / k) * i, y1 = y0 + ih / k, a0 = (iw / 2) * (i / k), a1 = (iw / 2) * ((i + 1) / k); s += `<path d="M${w / 2 - a0} ${y0}L${w / 2 + a0} ${y0}L${w / 2 + a1} ${y1}L${w / 2 - a1} ${y1}Z" fill="${chance(0.5) ? '#ddd' : '#fff'}" stroke="#222"/>`; }
  } else if (tipo === 'rala') {                                             // cuadrícula con pocas curvas y mucho blanco, como un gráfico escaneado
    s += `<path d="M${m} ${m * 0.5}V${h - m}H${w - m * 0.5}" stroke="#222" fill="none"/>`;
    for (let i = 1; i < entero(3, 7); i++) s += `<path d="M${m + (iw / 7) * i} ${m * 0.5}V${h - m}" stroke="#bbb"/>`;
    for (let j = 0; j < entero(1, 2); j++) { let d = ''; for (let i = 0; i < 6; i++) d += `${i ? 'L' : 'M'}${m + (iw * i) / 5} ${h - m - entre(0.1, 0.8) * ih}`; s += `<path d="${d}" fill="none" stroke="#222" stroke-width="1.5"/>`; }
  } else {                                                                  // mapa de bloques
    const k = entero(4, 9);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) s += `<rect x="${(w / k) * i}" y="${(h / k) * j}" width="${w / k}" height="${h / k}" fill="${chance(0.5) ? c1 : c2}" opacity="${entre(0.15, 1)}"/>`;
  }
  return s + '</svg>';
}

// ---------------------------------------------------------------- bloques (cada uno devuelve HTML con data-clase)
const bloque = (clase, etiqueta, contenido, estilo = '', extra = '') =>
  `<${etiqueta} data-clase="${clase}" ${extra} style="${estilo}">${contenido}</${etiqueta}>`;

let ctx;   // configuración de la página en curso
let contFig = 0, contTab = 0;

function bTitulo(nivel) {
  const t = textoTitulo(nivel);
  const num = ctx.numerar ? `${ctx.sec[0]}${nivel > 1 ? '.' + entero(1, 6) : ''} ` : '';
  const alin = nivel === 1 ? ctx.alinTitulo : 'left';
  const tam = nivel === 1 ? ctx.tam * entre(1.5, 2.1) : nivel === 2 ? ctx.tam * entre(1.2, 1.45) : ctx.tam * entre(1.02, 1.15);
  const sc = chance(0.15) ? 'font-variant:small-caps;' : '';
  return bloque('titulo', 'div', esc(num + t), `font-family:'${ctx.fTitulo}';font-weight:${ctx.pesoTitulo};font-size:${tam.toFixed(1)}px;line-height:1.2;text-align:${alin};margin:${(tam * 0.7).toFixed(0)}px 0 ${(tam * 0.4).toFixed(0)}px;break-after:avoid;break-inside:avoid;${sc}${ctx.mayusTitulo && nivel === 1 ? 'text-transform:uppercase;' : ''}`);
}
function bParrafo(opciones = {}) {
  const corto = !opciones.min && chance(ctx.pCorto);
  const t = esc(corto ? frase(30, 170) : parrafo(opciones.min || 0, opciones.max || 1400));
  const sangria = ctx.estiloParrafo !== 'espacio';
  const separa = ctx.estiloParrafo !== 'sangria';
  return bloque('parrafo', 'p', t, `margin:0 0 ${separa ? ctx.tam * ctx.espacioPar : 0}px;${sangria ? `text-indent:${ctx.tam * 1.5}px;` : ''}text-align:${ctx.justificar ? 'justify' : 'left'};hyphens:auto;orphans:2;widows:2;`);
}
function bLista() {
  const k = entero(2, 8);
  const tipo = pesos([['num', 3], ['num)', 2], ['punto', 3], ['guion', 2], ['letra', 2], ['romano', 1], ['parentesis', 1]]);
  const marca = elegir(['•', '–', '▪', '‣', '○', '*']);
  const romanos = ['i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii'];
  const sangriaLista = ctx.tam * entre(1.3, 2.2);
  const izq = ctx.tam * entre(0.2, 1.4);
  const sep = chance(0.3) ? 0 : ctx.tam * entre(0.1, 0.5);
  const corto = chance(0.3);
  let html = '';
  for (let i = 0; i < k; i++) {
    const m = tipo === 'num' ? `${i + 1}.` : tipo === 'num)' ? `${i + 1})` : tipo === 'letra' ? `${String.fromCharCode(97 + i)})` : tipo === 'romano' ? `${romanos[i]}.` : tipo === 'parentesis' ? `(${i + 1})` : marca;
    const largo = corto ? frase(12, 45) : chance(0.35) ? frase(50, 110) + ' ' + frase(30, 80) : frase(25, 100);
    const nivel = chance(0.12) ? ctx.tam * 1.4 : 0;
    html += bloque('lista', 'div', `<span>${m}</span> ${esc(largo)}`, `padding-left:${sangriaLista}px;text-indent:-${sangriaLista * 0.85}px;margin:0 0 ${sep}px ${izq + nivel}px;break-inside:avoid;`);
  }
  return html + `<div style="height:${ctx.tam * 0.5}px"></div>`;
}
function bFigura() {
  const k = pesos([[1, 7], [2, 2]]);
  const wrel = entre(0.55, 1) * (k === 2 ? 1 : 0.9);
  const aw = ctx.anchoColumna * wrel;
  const ah = aw * entre(0.35, chance(0.25) ? 1.1 : 0.8) / (k === 2 ? 1.3 : 1);
  let imgs = '';
  for (let i = 0; i < k; i++) imgs += `<div class="img-box" style="display:inline-block;margin:0 ${k === 2 ? 4 : 0}px;line-height:0">${svgGrafico(Math.round(aw / k - 6), Math.round(ah))}</div>`;
  contFig++;
  const sinPie = chance(0.12);
  const pie = sinPie ? '' : bloque('pie_de_foto', 'div', `${esc(elegir(ctx.palFigura))} ${contFig}${elegir(['.', ':', ' —'])} ${esc(frase(25, 100))}`, `font-size:${(ctx.tam * 0.88).toFixed(1)}px;margin-top:${ctx.tam * 0.35}px;break-inside:avoid;text-align:${chance(0.7) ? 'left' : 'center'};${chance(0.3) ? 'font-style:italic;' : ''}`);
  return `<div style="break-inside:avoid;margin:${ctx.tam * 0.4}px 0 ${ctx.tam * 0.7}px;text-align:center" ${''}><div data-clase="imagen" style="display:inline-block;line-height:0">${imgs}</div>${pie}</div>`;
}
function bTabla() {
  const cols = entero(2, ctx.anchoColumna < 230 ? 3 : ctx.anchoColumna < 330 ? 4 : 6), filas = entero(3, 9);
  const estilo = pesos([['rejilla', 3], ['reglas', 3], ['cebra', 2], ['sin', 1]]);
  const num = () => chance(0.5) ? (rnd() * 1000).toFixed(chance(0.5) ? 0 : 1) : `${(rnd() * 100).toFixed(1)} %`;
  let html = `<table data-clase="tabla" style="border-collapse:collapse;width:${chance(0.7) ? '100%' : 'auto'};max-width:100%;table-layout:${chance(0.5) ? 'fixed' : 'auto'};overflow-wrap:anywhere;font-size:${(ctx.tam * 0.85).toFixed(1)}px;${estilo === 'reglas' ? 'border-top:2px solid #222;border-bottom:2px solid #222;' : ''}">`;
  html += '<thead><tr>' + Array.from({ length: cols }, () => `<th style="padding:3px 6px;text-align:left;${estilo === 'rejilla' ? 'border:1px solid #333;' : 'border-bottom:1px solid #333;'}${estilo === 'cebra' ? 'background:#e3e3e3;' : ''}">${esc(palabras(1, 2))}</th>`).join('') + '</tr></thead><tbody>';
  for (let r = 0; r < filas; r++) {
    html += `<tr style="${estilo === 'cebra' && r % 2 ? 'background:#f1f1f1;' : ''}">` + Array.from({ length: cols }, (_, c) => `<td style="padding:3px 6px;${c ? 'text-align:right;' : ''}${estilo === 'rejilla' ? 'border:1px solid #333;' : ''}">${c === 0 ? esc(palabras(1, 3)) : num()}</td>`).join('') + '</tr>';
  }
  html += '</tbody></table>';
  contTab++;
  const pieHtml = bloque('pie_de_foto', 'div', `${esc(elegir(ctx.palTabla))} ${contTab}${elegir(['.', ':'])} ${esc(frase(25, 90))}`, `font-size:${(ctx.tam * 0.88).toFixed(1)}px;margin:${ctx.tam * 0.3}px 0;`);
  const arriba = chance(0.6);
  return `<div style="break-inside:avoid;margin:${ctx.tam * 0.5}px 0 ${ctx.tam * 0.8}px">${chance(0.9) ? (arriba ? pieHtml + html : html + pieHtml) : html}</div>`;
}
function bCita() {
  return bloque('parrafo', 'blockquote', esc(parrafo(120, 500)), `margin:${ctx.tam * 0.3}px ${ctx.tam * 1.6}px ${ctx.tam * 0.7}px;font-style:italic;font-size:${(ctx.tam * 0.95).toFixed(1)}px;break-inside:avoid;`);
}
function bCodigo() {
  const cuerpo = Array.from({ length: entero(3, 9) }, () => ' '.repeat(entero(0, 3) * 2) + palabras(2, 5).replace(/\s+/g, () => elegir([' = ', '_', '(', ' + ', ', ']))).join('\n');
  return bloque('parrafo', 'pre', esc(cuerpo), `font-family:'${ctx.fMono}',monospace;font-size:${(ctx.tam * 0.85).toFixed(1)}px;background:${chance(0.5) ? '#f2f2f2' : 'transparent'};padding:6px;margin:${ctx.tam * 0.4}px 0;white-space:pre-wrap;break-inside:avoid;`);
}
function bEcuacion() {
  const v = () => elegir(['x', 'y', 'n', 'k', 'α', 'β', 'λ', 'μ']);
  const f = `${v()} = ${elegir(['∑', '∫', ''])}${v()}${elegir(['²', '₁', '³', ''])} ${elegir(['+', '−', '×'])} ${(rnd() * 9).toFixed(1)}${v()}`;
  return bloque('parrafo', 'div', `${esc(f)}<span style="float:right">(${entero(1, 40)})</span>`, `text-align:center;margin:${ctx.tam * 0.5}px 0;font-style:italic;`);
}
function bBibliografia(k) {
  let h = '';
  for (let i = 0; i < k; i++) {
    const t = `${apellido()}, ${iniciales()}${chance(0.5) ? ' ' + iniciales() : ''} (${entero(1890, 2024)}). ${mayus1(sinPunto(frase(30, 90)))}. ${mayus1(palabras(1, 3))}, ${entero(1, 60)}(${entero(1, 12)}), ${entero(1, 300)}–${entero(301, 600)}.`;
    h += bloque('parrafo', 'div', esc(t), `padding-left:${ctx.tam * 2}px;text-indent:-${ctx.tam * 2}px;margin:0 0 ${ctx.tam * 0.45}px;text-align:left;break-inside:avoid;`);
  }
  return h;
}
function bIndice(k) {
  let h = '';
  for (let i = 0; i < k; i++) {
    const nivel = chance(0.7) ? 0 : 1;
    const t = esc(`${nivel === 0 ? ctx.palCap + ' ' + (i + 1) + '. ' : ''}${mayus1(palabras(2, 7))}`);
    h += bloque('lista', 'div', `<span>${t}</span><span style="float:right">${entero(1, 400)}</span>`, `margin:0 0 ${ctx.tam * 0.4}px ${nivel * ctx.tam * 1.5}px;`);
  }
  return h;
}

// ---------------------------------------------------------------- una página
async function pagina(ctxPagina) {
  const e = ctxPagina;
  const lang = elegir(['es', 'en', 'fr', 'de', 'it', 'pt']);
  L = textos[lang];
  contFig = 0; contTab = 0;
  const tamPag = pesos([[[794, 1123], 4], [[816, 1056], 3], [[600, 900], 2], [[700, 1000], 1], [[1000, 700], 0.3]]);
  const [W, H] = tamPag;
  const serif = chance(0.7);
  const famCuerpo = elegir(serif ? SERIF : SANS);
  const famTitulo = chance(0.6) ? (chance(0.5) ? famCuerpo : elegir(chance(0.5) ? SANS : DISPLAY)) : famCuerpo;
  const famMono = MONO.length ? elegir(MONO) : famCuerpo;
  const nCol = W > H ? pesos([[2, 3], [3, 3], [1, 2]]) : pesos([[1, 55], [2, 35], [3, 10]]);
  const margenL = W * entre(0.07, 0.15), margenR = margenL * entre(0.8, 1.2), margenT = H * entre(0.07, 0.12), margenB = H * entre(0.07, 0.12);
  const tam = nCol === 3 ? entre(10, 13) : nCol === 2 ? entre(11, 15) : entre(13, 18);
  const gap = entre(14, 34);
  const anchoUtil = W - margenL - margenR;
  const anchoColumna = (anchoUtil - gap * (nCol - 1)) / nCol;
  const tipo = pesos([['texto', 80], ['indice', 5], ['bibliografia', 5], ['figuras', 5], ['tablas', 5]]);
  const papel = chance(0.7) ? '#ffffff' : elegir(['#fbf8ef', '#f6f1e3', '#fdfdfb', '#f3f3f3']);
  const tinta = chance(0.7) ? '#111' : elegir(['#222', '#2a2a2a', '#000']);
  ctx = {
    tam, anchoColumna, estiloParrafo: pesos([['sangria', 50], ['espacio', 35], ['ambos', 15]]), espacioPar: entre(0.3, 0.9), pCorto: chance(0.3) ? 0.45 : 0.08, justificar: chance(0.6),
    alinTitulo: pesos([['left', 5], ['center', 3]]), fTitulo: 'FT', fMono: 'FM', pesoTitulo: chance(0.75) ? 700 : 400, mayusTitulo: chance(0.2),
    numerar: chance(0.4), sec: [entero(1, 9)],
    palFigura: lang === 'es' ? ['Figura', 'Fig.', 'Gráfico'] : lang === 'fr' ? ['Figure', 'Fig.'] : lang === 'de' ? ['Abbildung', 'Abb.'] : lang === 'it' ? ['Figura', 'Fig.'] : lang === 'pt' ? ['Figura', 'Fig.'] : ['Figure', 'Fig.', 'Chart'],
    palTabla: lang === 'es' ? ['Tabla', 'Cuadro'] : lang === 'fr' ? ['Tableau'] : lang === 'de' ? ['Tabelle'] : lang === 'it' ? ['Tabella'] : lang === 'pt' ? ['Tabela', 'Quadro'] : ['Table'],
    palCap: lang === 'es' ? 'Capítulo' : lang === 'fr' ? 'Chapitre' : lang === 'de' ? 'Kapitel' : lang === 'it' ? 'Capitolo' : lang === 'pt' ? 'Capítulo' : 'Chapter',
  };
  const rasgos = { idioma: lang, columnas: nCol, tipo, tam: Math.round(tam), serif };

  // contenido del cuerpo
  let cuerpo = '';
  const partida = chance(0.18);                       // página parcial (final de capítulo, etc.)
  const limite = partida ? entero(3, 10) : 60;
  let n = 0;
  const agregar = (h) => { cuerpo += h; n++; };
  if (tipo === 'indice') { agregar(bTitulo(1)); agregar(bIndice(entero(12, 40))); }
  else if (tipo === 'bibliografia') { agregar(bTitulo(chance(0.6) ? 1 : 2)); agregar(bBibliografia(entero(12, 40))); }
  else {
    if (chance(0.45)) agregar(bTitulo(pesos([[1, 2], [2, 3]])));
    while (n < limite) {
      const r = tipo === 'figuras' ? pesos([['figura', 5], ['parrafo', 2], ['titulo', 1]])
        : tipo === 'tablas' ? pesos([['tabla', 5], ['parrafo', 2], ['titulo', 1]])
          : pesos([['parrafo', 52], ['titulo', 12], ['lista', 8], ['figura', 8], ['tabla', 6], ['cita', 3], ['codigo', 2], ['ecuacion', 3], ['parrafos', 12]]);
      if (r === 'parrafo') agregar(bParrafo());
      else if (r === 'parrafos') { for (let i = 0; i < entero(2, 4); i++) agregar(bParrafo()); }
      else if (r === 'titulo') { agregar(bTitulo(pesos([[2, 3], [3, 3], [1, 1]]))); agregar(bParrafo()); }
      else if (r === 'lista') agregar(bLista());
      else if (r === 'figura') agregar(bFigura());
      else if (r === 'tabla') agregar(bTabla());
      else if (r === 'cita') agregar(bCita());
      else if (r === 'codigo') agregar(bCodigo());
      else if (r === 'ecuacion') agregar(bEcuacion());
    }
  }

  // cabecera del documento que cruza las columnas (título grande, a veces con autores y resumen)
  let cabeceraDoc = '';
  if (nCol > 1 && tipo === 'texto' && chance(0.35)) {
    cabeceraDoc = bTitulo(1) + bloque('parrafo', 'div', esc(`${apellido()}, ${apellido()}, ${apellido()}`), `text-align:center;font-size:${(tam * 0.95).toFixed(1)}px;margin-bottom:${tam * 0.6}px`) + (chance(0.5) ? bParrafo({ min: 250, max: 700 }) : '');
  }

  // notas al pie (V1: párrafos pequeños al final del cuerpo, tras una regla fina)
  let notas = '';
  if (tipo === 'texto' && chance(0.2)) {
    notas = `<div style="border-top:1px solid #333;width:30%;margin:${tam * 0.4}px 0 ${tam * 0.3}px"></div>`;
    for (let i = 0; i < entero(1, 3); i++) notas += bloque('parrafo', 'div', `${i + 1} ${esc(frase(60, 110) + ' ' + frase(30, 80))}`, `font-size:${(tam * 0.8).toFixed(1)}px;margin:0 0 ${tam * 0.2}px;text-align:left;`);
  }

  // encabezado y pie
  const sup = [];
  const tituloCorrido = esc(mayus1(palabras(2, 6)));
  const numPag = entero(1, 480);
  const estiloEnc = `font-size:${(tam * 0.82).toFixed(1)}px;${chance(0.3) ? 'font-variant:small-caps;' : ''}${chance(0.3) ? 'font-style:italic;' : ''}color:#222;`;
  let enc = '', pie = '';
  const alterna = chance(0.5), parPag = numPag % 2 === 0;
  if (chance(0.7)) {
    const lado = alterna ? (parPag ? 'left' : 'right') : elegir(['left', 'center', 'right']);
    enc += bloque('encabezado_pie', 'div', tituloCorrido, `position:absolute;top:${margenT * 0.45}px;${lado === 'center' ? `left:${margenL}px;right:${margenR}px;text-align:center;` : `${lado}:${lado === 'left' ? margenL : margenR}px;`}${estiloEnc}`);
    if (chance(0.45)) enc += bloque('encabezado_pie', 'div', String(numPag), `position:absolute;top:${margenT * 0.45}px;${lado === 'left' ? `right:${margenR}px;` : `left:${margenL}px;`}${estiloEnc}`);
    if (chance(0.3)) enc += `<div style="position:absolute;top:${margenT * 0.45 + tam * 1.5}px;left:${margenL}px;right:${margenR}px;border-top:1px solid #666"></div>`;
  }
  if (chance(0.75)) {
    const lado = elegir(['left', 'center', 'right']);
    pie += bloque('encabezado_pie', 'div', String(numPag), `position:absolute;bottom:${margenB * 0.4}px;${lado === 'center' ? `left:${margenL}px;right:${margenR}px;text-align:center;` : `${lado}:${lado === 'left' ? margenL : margenR}px;`}${estiloEnc}`);
    if (chance(0.15)) pie += bloque('encabezado_pie', 'div', esc(mayus1(palabras(3, 7))), `position:absolute;bottom:${margenB * 0.4}px;${lado === 'left' ? `right:${margenR}px;` : `left:${margenL}px;`}${estiloEnc}`);
  }

  const alturaCuerpo = H - margenT - margenB;
  const html = `<!doctype html><html lang="${lang}"><head><meta charset="utf-8"><style>
${cssFuente('FC', famCuerpo)}${famTitulo === famCuerpo ? '' : cssFuente('FT', famTitulo)}${famMono === famCuerpo ? '' : cssFuente('FM', famMono)}
html,body{margin:0;padding:0;background:${papel}}
#pagina{position:relative;width:${W}px;height:${H}px;overflow:hidden;background:${papel};color:${tinta};font-family:'FC',${serif ? 'serif' : 'sans-serif'};font-size:${tam.toFixed(1)}px;line-height:${entre(1.25, 1.6).toFixed(2)};}
#cuerpo{position:absolute;left:${margenL}px;top:${margenT}px;width:${anchoUtil}px;height:${alturaCuerpo}px;display:flex;flex-direction:column;}
#columnas{flex:1 1 0;min-height:0;column-count:${nCol};column-gap:${gap}px;column-fill:auto;overflow:hidden;${chance(0.15) && nCol > 1 ? `column-rule:1px solid #999;` : ''}}
#columnas > *{max-width:100%}
table{max-width:100%}
</style></head><body><div id="pagina">${enc}<div id="cuerpo">${cabeceraDoc}<div id="columnas">${cuerpo}</div>${notas}</div>${pie}</div></body></html>`
    .replace(/font-family:'FT'/g, famTitulo === famCuerpo ? "font-family:'FC'" : "font-family:'FT'")
    .replace(/font-family:'FM'/g, famMono === famCuerpo ? "font-family:'FC'" : "font-family:'FM'");
  return { html, W, H, rasgos };
}

// ---------------------------------------------------------------- medida en el navegador
const MEDIR = () => {
  const lienzo = document.getElementById('columnas').getBoundingClientRect();
  const cuerpoBox = document.getElementById('cuerpo').getBoundingClientRect();
  const pag = document.getElementById('pagina').getBoundingClientRect();
  const dentro = (r, c) => r.left >= c.left - 1 && r.right <= c.right + 1 && r.top >= c.top - 1 && r.bottom <= c.bottom + 1;
  const union = (rs) => [Math.min(...rs.map((r) => r.left)), Math.min(...rs.map((r) => r.top)), Math.max(...rs.map((r) => r.right)), Math.max(...rs.map((r) => r.bottom))];
  const salida = [];
  for (const el of document.querySelectorAll('[data-clase]')) {
    const clase = el.dataset.clase;
    const enColumnas = !!el.closest('#columnas');
    const limite = enColumnas ? lienzo : null;
    let cajas = [];
    if (clase === 'imagen' || clase === 'tabla') {
      const r = el.getBoundingClientRect();
      if (r.width > 2 && r.height > 2 && (!limite || dentro(r, limite))) cajas = [[r.left, r.top, r.right, r.bottom]];
    } else {
      const rango = document.createRange();
      rango.selectNodeContents(el);
      const cs = getComputedStyle(el);
      const lh = parseFloat(cs.lineHeight) || parseFloat(cs.fontSize) * 1.2;
      // El rectángulo de la tipografía puede ser más alto que el interlineado: se recorta al interlineado (centrado)
      // para que las cajas de dos bloques vecinos no se pisen.
      let rs = [...rango.getClientRects()].filter((r) => r.width > 1 && r.height > 1).map((r) => {
        const h = Math.min(r.height, lh), t = r.top + (r.height - h) / 2;
        return { left: r.left, right: r.right, top: t, bottom: t + h, width: r.width, height: h };
      });
      if (limite) rs = rs.filter((r) => dentro(r, limite));
      // Separa por columna (por la geometría de las columnas, no por el texto: la viñeta de una lista queda
      // fuera del texto). Un párrafo partido entre dos columnas da un bloque en cada una.
      const grupos = [];
      const nC = enColumnas ? parseInt(getComputedStyle(document.getElementById('columnas')).columnCount, 10) || 1 : 1;
      const gap = enColumnas ? parseFloat(getComputedStyle(document.getElementById('columnas')).columnGap) || 0 : 0;
      const anchoC = (lienzo.width - gap * (nC - 1)) / nC;
      for (const r of rs) {
        const k = enColumnas ? Math.min(nC - 1, Math.max(0, Math.floor(((r.left + r.right) / 2 - lienzo.left) / (anchoC + gap)))) : 0;
        let g = grupos.find((gr) => gr.k === k);
        if (!g) { g = { k, x0: r.left, rs: [] }; grupos.push(g); }
        g.rs.push(r); g.x0 = Math.min(g.x0, r.left);
      }
      grupos.sort((a, b) => a.x0 - b.x0);
      cajas = grupos.map((g) => union(g.rs));
    }
    for (const c of cajas) salida.push({ clase, caja: c.map((v, i) => v - (i % 2 ? pag.top : pag.left)) });
  }
  return { bloques: salida, cuerpo: [cuerpoBox.left - pag.left, cuerpoBox.top - pag.top, cuerpoBox.right - pag.left, cuerpoBox.bottom - pag.top] };
};

// ---------------------------------------------------------------- principal
async function main() {
  fs.mkdirSync(SALIDA, { recursive: true });
  const tmp = path.join(SALIDA, '_tmp');
  fs.mkdirSync(tmp, { recursive: true });
  const nav = await chromium.launch({ channel: 'msedge', headless: true, args: ['--allow-file-access-from-files', '--force-device-scale-factor=1'] });
  let hechas = 0, descartadas = 0;
  for (let k = INICIO; k < INICIO + N; k++) {
    rnd = mulberry32(SEMILLA * 1000003 + k);
    const id = 's' + String(k).padStart(6, '0');
    const { html, W, H, rasgos } = await pagina({});
    const archivo = path.join(tmp, id + '.html');
    fs.writeFileSync(archivo, html);
    const dsf = pesos([[1, 3], [1.25, 3], [1.5, 2]]);
    const ctxNav = await nav.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: dsf });
    const pg = await ctxNav.newPage();
    try {
      await pg.goto('file:///' + archivo.replace(/\\/g, '/'));
      await pg.evaluate(() => document.fonts.ready);
      const r = await pg.evaluate(MEDIR);
      const cuerpoVisible = r.bloques.filter((b) => b.clase !== 'encabezado_pie');
      if (cuerpoVisible.length < 2) { descartadas++; continue; }
      // orden de lectura: el orden del DOM; encabezado_pie fuera (0)
      let orden = 0;
      const bloques = r.bloques.map((b) => ({ clase: b.clase, caja: b.caja.map((v) => Math.round(v * dsf * 10) / 10), orden: b.clase === 'encabezado_pie' ? 0 : ++orden }));
      await pg.screenshot({ path: path.join(SALIDA, id + '.png'), type: 'png' });
      fs.writeFileSync(path.join(SALIDA, id + '.json'), JSON.stringify({ id, ancho: Math.round(W * dsf), alto: Math.round(H * dsf), escala: dsf, bloques, rasgos }));
      hechas++;
    } finally {
      await ctxNav.close();
      fs.rmSync(archivo, { force: true });
    }
  }
  await nav.close();
  console.log(`${hechas} páginas en ${SALIDA} (${descartadas} descartadas por casi vacías)`);
}
main();

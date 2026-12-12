"""Entrena Dispositor (zonas) desde cero con páginas sintéticas del generador.
Guarda entrenamientos/<nombre>/{mejor.pt,ultimo.pt,registro.jsonl}. «mejor» se elige por la validación SINTÉTICA (no por el banco real, para no ajustar contra el examen);
el banco real se mide y se anota en cada punto de control.
Uso: py entrenar.py --nombre zonas --datos <DISPOSITOR_DATOS>/sintetico/paginas --pasos 3000 --procesos 8
"""
from rutas import DATOS
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datos import Sintetico
from evaluar import evaluar_real
from modelo_dispositor import Dispositor, parametros, CLASES

AQUI = Path(__file__).resolve().parent


def perdida(logits, obj):
    bce = F.binary_cross_entropy_with_logits(logits, obj)
    p = torch.sigmoid(logits)
    dim = (0, 2, 3)
    dice = 1 - (2 * (p * obj).sum(dim) + 1) / (p.sum(dim) + obj.sum(dim) + 1)
    return bce + dice.mean()


@torch.no_grad()
def validar(modelo, datos, dispositivo):
    modelo.eval()
    tp = torch.zeros(len(CLASES)); fp = torch.zeros(len(CLASES)); fn = torch.zeros(len(CLASES))
    for im, obj in datos:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = modelo(im.to(dispositivo).float() / 255) > 0
        o = obj.to(dispositivo).bool()
        tp += (p & o).sum((0, 2, 3)).cpu(); fp += (p & ~o).sum((0, 2, 3)).cpu(); fn += (~p & o).sum((0, 2, 3)).cpu()
    modelo.train()
    f1 = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    return f1.mean().item(), f1.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--nombre', default='zonas')
    p.add_argument('--datos', nargs='+', required=True)
    p.add_argument('--validacion', default=str(DATOS / 'sintetico/prueba2'))
    p.add_argument('--pasos', type=int, default=3000)
    p.add_argument('--lote', type=int, default=16)
    p.add_argument('--procesos', type=int, default=8)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--cada', type=int, default=500)
    p.add_argument('--inicio', default='')          # pesos de partida (afinar un entrenamiento anterior)
    p.add_argument('--n_sint', type=int, default=0)   # usar solo las N primeras páginas sintéticas
    p.add_argument('--reales', nargs='*', default=[])  # carpetas de páginas reales anotadas (mismo formato) que se repiten --rep veces
    p.add_argument('--rep', type=int, default=1)
    a = p.parse_args()
    salida = AQUI / 'entrenamientos' / a.nombre
    salida.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    modelo = Dispositor().to(dev)
    if a.inicio: modelo.load_state_dict(torch.load(a.inicio, map_location=dev, weights_only=False)['modelo']); print('parte de', a.inicio, flush=True)
    print(f'{parametros(modelo):,} parámetros; {a.pasos} pasos de {a.lote} páginas', flush=True)
    opt = torch.optim.AdamW(modelo.parameters(), lr=a.lr, weight_decay=1e-2)
    prog = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.pasos, pct_start=0.1)
    val_ds = Sintetico([a.validacion], entrenar=False)
    val = list(DataLoader(val_ds, batch_size=8, num_workers=2))
    from torch.utils.data import ConcatDataset
    ds = ConcatDataset([Sintetico(a.datos, n=a.n_sint or None)] + [Sintetico([r]) for r in a.reales for _ in range(a.rep)])
    print(f'{len(ds)} páginas de entrenamiento, {len(val_ds)} de validación sintética', flush=True)
    cargador = DataLoader(ds, batch_size=a.lote, shuffle=True, drop_last=True, num_workers=a.procesos, prefetch_factor=4, persistent_workers=True)
    registro = open(salida / 'registro.jsonl', 'a', encoding='utf-8')
    mejor, t0, acum, paso = -1.0, time.time(), 0.0, 0
    while paso < a.pasos:
        for im, obj in cargador:
            paso += 1
            im, obj = im.to(dev, non_blocking=True).float() / 255, obj.to(dev, non_blocking=True).float()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = modelo(im)
            l = perdida(logits.float(), obj)
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
            opt.step(); prog.step()
            acum += l.item()
            if paso % 50 == 0:
                print(f'paso {paso}  pérdida {acum / 50:.4f}  {paso / (time.time() - t0):.2f} pasos/s', flush=True)
                acum = 0.0
            if paso % a.cada == 0 or paso == a.pasos:
                f1, por = validar(modelo, val, dev)
                real = evaluar_real(modelo, dev, banco=str(DATOS / 'banco-examen/paginas'))
                print(f'  >> paso {paso}: sintético F1 píxeles {f1:.4f} | banco real F1 de bloques global {real["global"]:.3f}  ' + '  '.join(f'{k} {v:.2f}' for k, v in real.items() if k != 'global'), flush=True)
                registro.write(json.dumps({'paso': paso, 'sintetico': f1, 'por_clase': por, 'real': real, 'hora': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n'); registro.flush()
                meta = {'experimento': a.nombre}
                torch.save({'modelo': modelo.state_dict(), 'paso': paso, 'meta': meta}, salida / 'ultimo.pt')
                if f1 > mejor:
                    mejor = f1
                    torch.save({'modelo': modelo.state_dict(), 'paso': paso, 'f1': f1, 'meta': meta}, salida / 'mejor.pt')
            if paso >= a.pasos:
                break
    print('Terminado.', flush=True)


if __name__ == '__main__':
    main()

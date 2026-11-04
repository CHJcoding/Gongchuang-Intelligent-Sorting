import numpy as np, cv2
bgr = cv2.imread('/tmp/diag.jpg')
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
H, S, V = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)

def q(mask, name):
    if mask.sum() == 0:
        print('   %-12s n=0' % name); return
    print('   %-12s n=%6d  H %3d/%3d/%3d  S %3d/%3d/%3d  V %3d/%3d/%3d' % (name, int(mask.sum()),
        np.percentile(H[mask],5), np.median(H[mask]), np.percentile(H[mask],95),
        np.percentile(S[mask],5), np.median(S[mask]), np.percentile(S[mask],95),
        np.percentile(V[mask],5), np.median(V[mask]), np.percentile(V[mask],95)))

print('== RED 两段 ==')
q((S>=70)&(V>=90)&(H<=14), 'h0-14')
q((S>=70)&(V>=90)&(H>=160), 'h160-179')

print('== GREEN ==')
g = (H>=70)&(H<=115)&(S>=40)&(V>=40)
q(g, 'green all')
m8 = (g.astype(np.uint8))*255
ncc, lab, st, _ = cv2.connectedComponentsWithStats(m8, 8)
order = sorted(range(1, ncc), key=lambda i: -st[i,4])
main = lab == order[0]
q(main, 'main comp')
q(g & ~main, 'background')
print('   main bbox', tuple(int(v) for v in st[order[0]][:4]))
print('   背景 S p50/p90', np.median(S[g&~main]), np.percentile(S[g&~main],90))
print('   主块 S p10/p50/p90', np.percentile(S[main],10), np.median(S[main]), np.percentile(S[main],90))
for thr in (50,55,60,65,70):
    km = main & (S>=thr); bg = (g & ~main) & (S>=thr)
    print('   S>=%d  主块保留 %4.1f%%  背景残留 %5d px' % (thr, 100.0*km.sum()/main.sum(), int(bg.sum())))
for vhi in (100,110,120,130):
    km = main & (V<=vhi); bg = (g & ~main) & (V<=vhi)
    print('   V<=%d  主块保留 %4.1f%%  背景残留 %5d px' % (vhi, 100.0*km.sum()/main.sum(), int(bg.sum())))

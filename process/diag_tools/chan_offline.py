import numpy as np, cv2
bgr = cv2.imread('/tmp/diag.jpg')
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
H, S, V = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
B, G, R = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)

# 红大块
red = (S>=70)&(V>=90)&((H<=14)|(H>=160))
m8 = red.astype(np.uint8)*255
ncc, lab, st, _ = cv2.connectedComponentsWithStats(m8, 8)
i = 1 + int(np.argmax(st[1:,4]))
Rblob = lab == i
print('red blob bbox', tuple(int(v) for v in st[i][:4]), 'area', int(st[i,4]))
# 绿候选
g = (H>=70)&(H<=115)&(S>=40)&(V>=40)
m8 = g.astype(np.uint8)*255
ncc, lab, st, _ = cv2.connectedComponentsWithStats(m8, 8)
j = 1 + int(np.argmax(st[1:,4]))
Gblob = lab == j
print('green blob bbox', tuple(int(v) for v in st[j][:4]), 'area', int(st[j,4]))
bg = np.ones_like(Rblob, bool)
bg[int(st[j][1]):int(st[j][1]+st[j][3]), int(st[j][0]):int(st[j][0]+st[j][2])] = False
bg[Rblob] = False

def stats(mask, name):
    print('   %-8s n=%6d  B %3d/%3d/%3d  G %3d/%3d/%3d  R %3d/%3d/%3d  Vmed %3d  饱和(R=255) %4.1f%%' % (
        name, int(mask.sum()),
        np.percentile(B[mask],5), np.median(B[mask]), np.percentile(B[mask],95),
        np.percentile(G[mask],5), np.median(G[mask]), np.percentile(G[mask],95),
        np.percentile(R[mask],5), np.median(R[mask]), np.percentile(R[mask],95),
        np.median(V[mask]), 100.0*(R[mask]>=250).mean()))

print('== 通道分布 ==')
stats(Rblob, 'red')
stats(Gblob, 'green?')
stats(bg, 'bg')

print('== 判别式：box 内投票时用 R-G / G-R 的分离度 ==')
for mask, name in ((Rblob,'red'), (Gblob,'green?'), (bg,'bg')):
    rg = R[mask]-G[mask]; gr = -rg; gb = G[mask]-B[mask]
    print('   %-8s R-G p10/p50/p90 = %4d/%4d/%4d   G-R>25 占比 %4.1f%%   G-B>15 占比 %4.1f%%' % (
        name, np.percentile(rg,10), np.median(rg), np.percentile(rg,90),
        100.0*(gr>25).mean(), 100.0*(gb>15).mean()))

# dsw1 summary: 1217-1126-e62bcc14

| arm | R/DP | step mean ms | 3-visit spread | step p50 | AL | lines | vs A |
|---|---|---|---|---|---|---|---|
| A | 96 | 29.035 | 1.471 | 28.575 | 3.673 | 1789 |  |
| A | 104 | 30.132 | 2.231 | 29.501 | 3.683 | 1736 |  |
| A | 112 | 30.701 | 1.266 | 30.358 | 3.682 | 1748 |  |
| B | 96 | 28.673 | 0.622 | 28.508 | 3.674 | 1842 | -0.36 ms (-1.2 %) |
| B | 104 | 29.57 | 0.586 | 29.41 | 3.68 | 1793 | -0.56 ms (-1.9 %) |
| B | 112 | 30.422 | 0.421 | 30.369 | 3.682 | 1769 | -0.28 ms (-0.9 %) |
| C | 96 | 28.658 | 1.427 | 28.162 | 3.676 | 1847 | -0.38 ms (-1.3 %) |
| C | 104 | 29.422 | 0.605 | 29.082 | 3.682 | 1782 | -0.71 ms (-2.4 %) |
| C | 112 | 30.156 | 0.397 | 30.042 | 3.679 | 1787 | -0.55 ms (-1.8 %) |

Fit step = a + b x running (window lines): A: (18.232, 0.1125); B: (17.527, 0.1151); C: (18.82, 0.1014)
Retracted max: A: 0; B: 0; C: 0
Check (equal outputs / requests): A: {'C1 A/A': '0/8', 'C2 A/A': '0/256'}; B: {'C1 A/A': '0/8', 'C1 vs A': '0/8', 'C2 A/A': '0/256', 'C2 vs A': '0/256'}; C: {'C1 A/A': '0/8', 'C1 vs A': '0/8', 'C2 A/A': '0/256', 'C2 vs A': '0/256'}
Proof-line counts: A: FRONT_GRAPH=144, Traceback=33; B: K31_DSAMETA ENGAGED=32, K31_DSAMETA SKIP=11, K31_MOE_FRONT_MPREF ENGAGED=16, DROPWIDE=28, FRONT_GRAPH=880, Traceback=33; C: K31_DSAMETA ENGAGED=29, K31_DSAMETA SKIP=12, K31_MOE_FRONT_MPREF ENGAGED=16, wexp S4NS active=16, DROPWIDE=31, FRONT_GRAPH=880, Traceback=33

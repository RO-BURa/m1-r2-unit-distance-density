# m₁(ℝ²) ≤ 0.243026800 — 인증서와 검증기

주장: 단위거리를 피하는 평면 가측집합의 상밀도는 **0.243026800 이하**.
인증서 네 개: 다중 창 최종 0.243026800, 그 전 단계 0.243349189, 거울대칭 31점 창 하나 0.244403206, X₂₃ 재현 0.246979629.
상태: 기계 검증된 인증서. 수학자 검토는 받지 않음. 자세한 설명은 `m1-density-report.md` (한국어), `m1-note-en.md` (English).
계산 2026-12-14 (KST), 정리 2026-12-15. 계산과 문서 작성에 AI Assistant를 사용함.

## 다른 결과와의 관계 (2026-12-15에 확인한 범위)

| 출처 | 상계 | 상태 |
|---|---|---|
| Ambrus–Csiszárik–Matolcsi–Varga–Zsámboki (Math. Program. 2024, arXiv:2207.14179) | 0.2470 | 출판 |
| K. Henry (Zenodo, 2026-12-14, doi:10.5281/zenodo.25156794) | 0.243783 | 프리프린트, 유리수 정확 인증 |
| S. Galán (GitHub `decalion89/chromatic-number-of-the-plane`, 2026-10-11) | 0.243525 | 초안, 인증서 공개 |
| **이 저장소** | **0.243027** | 인증서 공개, 미검토 |
| Rényi AI 그룹 블로그 (2023-12-10) | 0.2415 | 발표만. 논문·인증서 없음 |

- Henry의 반사 σ(z) = x₆z̄는 이 저장소의 σ(z) = ωe·z̄와 같은 사상이다(x₆ = ωe). 그쪽 Sym31은 여기의 X₂₃ˢ와 같은 31점이고, 그쪽 Sym34_axis의 34점은 전부 여기의 X₃₆에 들어 있다(X₃₆ = Sym34_axis + 거울 쌍 하나).
- 거울대칭 폐포라는 발상은 같다. 이 저장소의 계산은 2026-12-14 (KST)에 따로 이루어졌고, 공개는 그 프리프린트가 먼저다.
- 이 저장소에만 있는 것: 여러 창이 스펙트럼 측도와 합동류를 공유하는 다중 창 LP, 위반 기반 행 선택. 자세한 대조는 보고서 1.4절.
- 발표값 0.2415에는 못 미친다.

## 검증만 하려면 (LP 코드 불필요)

필요: Python 3, numpy, python-flint.

```
python3 verify_m1.py cert_m1_final.json     # 약 20초:  ... upper density <= 0.243026800
python3 verify_m1.py cert_m1_stage1.json    # 약 20초:  0.243349189
python3 verify_m1.py cert_m1_x23s.json      # 약 60초:  0.244403206
python3 verify_m1.py cert_m1_x23.json       # 약 5초:   0.246979629
```

1단계(독립집합 위 최댓값)의 두 번째 검사 (C, 128비트 정수):

```
gcc -O2 -o mu_check mu_check.c
python3 dump_window.py cert_m1_final.json 1 w1.txt && ./mu_check w1.txt     # independent sets: 668422   max Psi: 13823376551
python3 dump_window.py cert_m1_final.json 2 w2.txt && ./mu_check w2.txt     # 354717 / 2867582700
python3 dump_window.py cert_m1_final.json 3 w3.txt && ./mu_check w3.txt     # 180418 / 9671171
```

`verify_m1.py`가 출력하는 μ의 분자와 같아야 함. 검증기가 확인하는 명제와 그 유도는 `verify_m1.py` 머리말에 있음.

## 점검 스크립트

```
python3 t_sound.py cert_m1_x23.json pairs,points,classes,beta,gamma,scale2,gamma_up,class_break
        # 변조한 인증서: 유효성을 유지하는 변조는 더 나쁜 값, 부등식을 깨는 변조는 거부되어야 함 (약 20초)
python3 conv_galan.py <Galán의 m1_x31.json> g.json && python3 verify_m1.py g.json     # 0.243523428 (그쪽 주장 0.24352462)
python3 conv_galan.py <Galán의 m1_x23.json> g.json && python3 verify_m1.py g.json     # 0.246988444 (그쪽 주장 0.24698967)
```

## 인증서를 다시 만들려면

필요: gcc(OpenMP), scipy. 2코어·8GB 기준.

```
./build.sh                                        # C 보조 라이브러리 2개
python3 mw.py 3,4,10                              # X₂₃: 3차 / 4차 / 전 차수 -> 0.250304 / 0.247574 / 0.246977
python3 t_sym.py "x23;m1_1_1.5:5" 10 0.2462       # 다중 창 예 -> 0.246145
python3 cert.py "x23s:12" out.json 0.2444         # X₂₃ˢ 전 차수 인증서 (약 30분)
python3 final_run.py out.json 2500                # 최종 다중 창. out_stage1.json과 out.json을 씀 (수 시간, 메모리 5GB 이상)
```

창 이름: `x23`, `x23s`(거울대칭 폐포), `x31g`(Galán 31점), `x36`(그 거울대칭 폐포), `mA_B_r`(스핀들 모듈 창), `oI,J,..`(D₆ 궤도 합집합. 번호는 `explore.py`). `이름:k`는 합동 조건 차수 상한.
부동소수 LP는 인증서를 찾는 데만 쓰이고, 결과의 타당성은 검증기만으로 결정됨.

## 파일

| 파일 | 내용 |
|---|---|
| `verify_m1.py` | 검증기 (인증서 JSON만 읽음) |
| `mu_check.c`, `dump_window.py` | 1단계의 C 검사 |
| `cert_m1_final.json`, `cert_m1_stage1.json`, `cert_m1_x23s.json`, `cert_m1_x23.json` | 인증서 |
| `mw.py`, `cwin.py`, `x23.py`, `cert.py`, `t_sym.py`, `rowgen.py`, `final_run.py`, `explore.py`, `wfam.py` | LP 모델, 점 집합, 인증서 추출 |
| `sym.py`, `ipm.py`, `lp3.py`, `win.py`, `price.c`, `wcols.c`, `build.sh` | 내점법 솔버 |
| `t_sound.py`, `conv_galan.py` | 점검용 |
| `m1-density-report.md`, `m1-note-en.md` | 설명 |
| `SHA256SUMS.txt` | 파일 해시 |

인증서 형식: `scale`(공통 분모), `beta`, `gamma`(정수 분자), `windows`: 각 창의 `points`(ℤ[ω,e]의 정수 좌표 (n₁,n₂,n₃,n₄) ↔ n₁ + n₂ω + n₃e + n₄ωe, ω = e^{iπ/3}, e = (5+i√11)/6)와 `terms` = [부분집합(점 번호, 합동 대응 순서), 정수 계수, 합동류 라벨(1·2점 항은 −1)].

## 주의

- 수학자의 검토를 거치지 않았음. 전체 검증기는 하나뿐이고(1단계만 C로 한 번 더 확인), 핵 부등식 단계는 python-flint(Arb)의 구간연산에 의존함.
- S. Galán의 독립 인증서 2개를 이 검증기가 그쪽 주장과 같은 값으로 통과시킴(그쪽 프로그램은 실행하지 않고 데이터만 읽음).
- 주기 집합으로 충분하다는 것, 자기상관의 Fourier 표현, J₀의 한계 같은 표준 사실은 문헌 그대로 쓰고 여기서 새로 증명하지 않음.
- 점 집합 X₂₃은 Ambrus 외의 Table 1, 추가 8점은 Galán 초안의 Table 1에서 가져옴.

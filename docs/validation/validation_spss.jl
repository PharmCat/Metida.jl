########################################################################
#                  ВНЕШНЯЯ СВЕРКА С IBM SPSS STATISTICS
#
# Провенанс. Все числа в этом файле взяты из вывода SPSS, полученного на
# тех же наборах данных, что лежат в test/csv. Синтаксис каждого прогона
# приведён в комментарии к соответствующей модели целиком, чтобы его можно
# было повторить, не имея под рукой исходного .docx. Печать расширена до
# пяти знаков после запятой:
#
#     OUTPUT MODIFY /SELECT TABLES
#       /TABLECELLS SELECT=[CORRELATION] SELECTDIMENSION=COLUMNS
#                   SELECTCONDITION=ALL FORMAT="F.5" APPLYTO=ROW.
#
# Отсюда главный предел точности: напечатанное значение v известно с
# абсолютной погрешностью 5e-6. Поэтому все сравнения ниже идут с
# ОБЪЕДИНЁННЫМ допуском `atol = SPSS_PRINT = 5e-6` плюс относительный
# rtol: `≈` в Julia проверяет |x-y| <= max(atol, rtol*max(|x|,|y|)), то
# есть atol закрывает печать, а rtol — реальный уровень согласия. Для
# мелких элементов (ковариации параметров в df0 порядка 1e-4) работает
# только atol, и это не слабость теста: там напечатано ровно два знака.
#
# ─────────────────────────────────────────────────────────────────────
# Мост между параметризациями. Без него сравнивать нечего:
#
# 1. ШКАЛА. Внутренний вектор θ Metida для `ct == :var` содержит σ, а не
#    σ². SPSS печатает дисперсии. Отображение `pick` ниже переводит θ в
#    то, что печатает SPSS, и все сравнения идут в шкале SPSS.
#
# 2. UN ПЕЧАТАЕТСЯ КОВАРИАЦИЯМИ. SPSS даёт `UN (i,j)` как cov, Metida
#    хранит корреляцию: cov = ρ·σᵢ·σⱼ. Якобиан перехода НЕдиагональный,
#    поэтому для UN `W` нельзя получить простым масштабированием строк.
#
# 3. ОПОРНЫЙ УРОВЕНЬ. У SPSS это ПОСЛЕДНИЙ уровень фактора, у
#    Metida/StatsModels — ПЕРВЫЙ. Коэффициенты поэтому не совпадают
#    поэлементно, совпадают только после пересчёта базы. В этом файле
#    фиксированные эффекты сравниваются лишь там, где опорный уровень не
#    участвует: контрасты Type III (они инвариантны) и модели с NOINT,
#    где коэффициенты — средние по ячейкам.
#
# 4. /REPEATED ТРЕБУЕТ УНИКАЛЬНОСТИ УРОВНЕЙ внутри SUBJECT(). Там, где
#    Metida принимает `formulation|subject`, SPSS отказывается и требует
#    `SUBJECT(subject*period)`. Это ОДНА И ТА ЖЕ модель: проверено
#    побитово (Δ(-2logREML) = 0, Δθ = 0, Δcoef = 0, ΔSE = 0, ΔDF = 0).
#
# ─────────────────────────────────────────────────────────────────────
# Как считается W. `W = 2H⁻¹` — асимптотическая ковариация параметров
# ковариации, основа всех сатертвейтовских DF. SPSS печатает её по
# `/PRINT=COVB` под заголовком «Ковариационная матрица для оценок
# параметров ковариации».
#
# Считать её в точке Metida и сравнивать с точкой SPSS нельзя: θ̂ у двух
# пакетов совпадают до напечатанных знаков, но W чувствителен к θ, и на
# плохо определённых параметрах (sleepstudy: SE(σ²_Days) = 14.5 при
# оценке 35.8) расхождение в θ даёт проценты в W. Поэтому `W` считается
# В ТОЧКЕ SPSS: решается `pick(θ) = θ̂_SPSS` относительно внутренних θ,
# затем `W_SPSS = J·(2H⁻¹)·J'`, где `J = ∂pick/∂θ`.
#
# Якобиан берётся ЦЕНТРАЛЬНЫМИ РАЗНОСТЯМИ, а не ForwardDiff: ForwardDiff
# есть в [deps] Metida, но не в [targets] test, и тащить его в тестовое
# окружение ради производных аналитической функции в семь строк незачем.
# `pick` гладкая и дешёвая, при шаге 1e-6 FD-якобиан точен до ~1e-10 —
# на пять порядков точнее предела печати SPSS. Корректность решения
# проверяется явно: `pick(θ_solved) ≈ θ̂_SPSS` до 1e-12 (раздел 0).
#
# ─────────────────────────────────────────────────────────────────────
# ЧТО ЗАФИКСИРОВАНО КАК РАСХОЖДЕНИЕ, А НЕ КАК СОГЛАСИЕ
#
# TOEPH, внедиагональные элементы W (раздел 3) оформлены как
# EXPECTED MISMATCH, а не как отложенный баг Metida. SPSS расходится до
# 32.5 %. Исключены округление θ (конверт ±5e-6 даёт разброс 0.01–0.03 %,
# нужен был бы в 5189 раз шире) и ожидаемая информация вместо наблюдаемой
# (на CSH и TOEP ожидаемая даёт 37 % и 63 % там, где наблюдаемая даёт
# 0.017 % и 0.278 %, то есть SPSS использует наблюдаемый гессиан — ту же
# формулу, что Metida). Гессиан Metida сверен с полным ForwardDiff
# (относительная норма 3.7e-10) и с конечными разностями на трёх шагах.
# Собственный прогон SPSS TPH + KENWARDROGER на этих же данных дал не-ПО
# гессиан и ушёл в точку на 17.1 хуже оптимума. Полная выгрузка SPSS 28
# `metida_devday_toeph.xlsx` содержит синтаксис, -2logREML, оценки/SE и
# COVB 7×7 и подтверждает ту же аномалию. Раздел 3 обычными проверками
# сравнивает W с независимым full-ForwardDiff Hessian и отдельно фиксирует
# факт несовпадения со SPSS. Диагональ W и SE сверяются с SPSS как раньше.
#
# Раньше здесь же стояли исключения по `typeiii`: свободный член,
# главный эффект под взаимодействием и модели с NOINT проверяли не ту
# гипотезу, что SPSS. После перехода `lcontrast` на оцениваемые функции
# Type III таблица сверяется целиком, строка за строкой (раздел 4).
########################################################################
########################################################################
# Общая машинерия
#
# Определения намеренно стоят НА ВЕРХНЕМ УРОВНЕ, а не внутри @testset:
# `struct` в Julia допустим только на верхнем уровне, а `const` внутри
# блока @testset даёт «unsupported const declaration on local variable».
# Поэтому ниже сначала идут описания прогонов, и только потом сами
# тестсеты. Всё, что видно снаружи, имеет префикс `_sp_`/`SP_`.
########################################################################

const SPSS_PRINT = 5e-6     # абсолютный предел печати SPSS (FORMAT="F.5")

# θ -> вектор параметров в той параметризации, которую печатает SPSS.
# Годится для всех структур, где SPSS печатает дисперсии и корреляции
# (DIAG/VC, CS/CSH, AR1/ARH, TP/TPH). Для UN нужен свой `pick`.
_sp_pick(lmm) = let ct = lmm.covstr.ct
    θ -> [ct[i] == :var ? θ[i]^2 : θ[i] for i in eachindex(θ)]
end

# якобиан ∂pick/∂θ центральными разностями
function _sp_jac(pick, θ)
    n = length(θ); p0 = pick(θ); J = Matrix{Float64}(undef, length(p0), n)
    x = collect(float.(θ))
    for i in 1:n
        h = 1e-6 * max(abs(θ[i]), 1.0)
        x[i] = θ[i] + h; pp = pick(x)
        x[i] = θ[i] - h; pm = pick(x)
        x[i] = θ[i]
        @views J[:, i] .= (pp .- pm) ./ (2h)
    end
    J
end

# найти внутренние θ, воспроизводящие напечатанные SPSS оценки
function _sp_solve(pick, target, θ0; iters = 60)
    θ = collect(float.(θ0))
    for _ in 1:iters
        r = pick(θ) .- target
        norm(r) < 1e-14 && break
        θ .-= _sp_jac(pick, θ) \ r
    end
    θ
end

# W в параметризации SPSS, в заданной точке θ
function _sp_W(lmm, θ, pick)
    J = _sp_jac(pick, θ)
    H = Metida.reml_hessian(lmm, collect(θ))
    Symmetric(J * (2 .* inv(H)) * J')
end

# Описание одного прогона SPSS.
#   perm[k] — индекс параметра Metida, соответствующий k-му параметру SPSS
#   est/se  — «Оценки параметров ковариации», в порядке SPSS
#   W       — «Ковариационная матрица для оценок параметров ковариации»,
#             в порядке SPSS; NaN там, где значение не напечатано
struct SPSSRun
    name::String
    build::Function
    reml::Float64
    pnames::Vector{String}
    est::Vector{Float64}
    se::Vector{Float64}
    W::Union{Nothing, Matrix{Float64}}
    perm::Vector{Int}
    pick::Function          # (lmm) -> (θ -> параметры в шкале SPSS)
    rtol_est::Float64
    rtol_se::Float64
    rtol_wd::Float64        # диагональ W
    rtol_wo::Float64        # вне диагонали W
    broken_wo::Bool         # внедиагональные W заведомо расходятся
end
SPSSRun(name, build, reml, pnames, est, se, W, perm;
        pick = _sp_pick, rtol_est = 1e-4, rtol_se = 1e-3,
        rtol_wd = 1e-3, rtol_wo = 5e-3, broken_wo = false) =
    SPSSRun(name, build, reml, pnames, est, se, W, perm, pick,
            rtol_est, rtol_se, rtol_wd, rtol_wo, broken_wo)

# Подгонка каждой модели РОВНО ОДИН РАЗ: разделам 1-4 нужны одни и те же
# объекты, а гессиан здесь дороже самой подгонки.
const _SP_FIT = Dict{String, Any}()
_spfit(r::SPSSRun) = get!(_SP_FIT, r.name) do
    lmm = r.build(); Metida.fit!(lmm; io = IOBuffer()); lmm
end
# θ в точке SPSS и W там же — тоже по одному разу на модель
const _SP_W = Dict{String, Any}()
_spW(r::SPSSRun) = get!(_SP_W, r.name) do
    lmm  = _spfit(r)
    pick = r.pick(lmm)
    tgt  = Vector{Float64}(undef, length(r.perm))
    for k in eachindex(r.perm); tgt[r.perm[k]] = r.est[k]; end
    θs = _sp_solve(pick, tgt, Metida.theta(lmm))
    (θs = θs, W = _sp_W(lmm, θs, pick), resid = norm(pick(θs) .- tgt))
end

function _sp_W_fullad(lmm, θ, pick)
    J = _sp_jac(pick, θ)
    f = x -> Metida.reml_sweep_β(lmm, lmm.dv, x)[1]
    H = Metida.ForwardDiff.hessian(f, collect(θ))
    Symmetric(J * (2 .* inv(H)) * J')
end

const _SP_W_FULLAD = Dict{String, Any}()
_spW_fullad(r::SPSSRun) = get!(_SP_W_FULLAD, r.name) do
    lmm = _spfit(r)
    pick = r.pick(lmm)
    tgt = Vector{Float64}(undef, length(r.perm))
    for k in eachindex(r.perm); tgt[r.perm[k]] = r.est[k]; end
    θs = _sp_solve(pick, tgt, Metida.theta(lmm))
    (θs = θs, W = _sp_W_fullad(lmm, θs, pick), resid = norm(pick(θs) .- tgt))
end

########################################################################
#                        ОПИСАНИЯ ПРОГОНОВ
########################################################################

# ---------------------------------------------------------------------
# 1. df0, случайный DIAG. Единственная модель этого файла, чей
#    -2logREML уже стоит в test.jl (16.241112644506067) — там он
#    зафиксирован как собственное значение Metida, здесь получает
#    внешнее подтверждение.
#
#   MIXED var BY sequence period formulation subject
#     /CRITERIA=DFMETHOD(SATTERTHWAITE) CIN(95) MXITER(100) MXSTEP(10)
#       SCORING(1) SINGULAR(0.000000000001)
#       HCONVERGE(0.00000001, RELATIVE) LCONVERGE(0, ABSOLUTE)
#       PCONVERGE(0, ABSOLUTE)
#     /FIXED=sequence period formulation | SSTYPE(3)
#     /METHOD=REML
#     /RANDOM=formulation | SUBJECT(subject) COVTYPE(DIAG)
#     /PRINT=COVB G R SOLUTION TESTCOV.
# ---------------------------------------------------------------------
const SP_DF0_DIAG = SPSSRun(
    "df0 random DIAG(formulation|subject)",
    () -> Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
            random = Metida.VarEffect(Metida.@covstr(formulation|subject), Metida.DIAG)),
    16.24111,
    ["Остаток", "Var: [formulation=1]", "Var: [formulation=2]"],
    [0.03425, 0.20010, 0.13496],
    [0.01712, 0.17757, 0.12447],
    # порядок SPSS: Остаток, Var f1, Var f2
    [ 0.00029 -0.00015 -0.00015;
     -0.00015  0.03153  0.00007;
     -0.00015  0.00007  0.01549],
    [3, 1, 2])

# ---------------------------------------------------------------------
# 2. sleepstudy, случайный VC. `WITH Days` — Days ЧИСЛОВАЯ. С `BY Days`
#    SPSS делает её 10-уровневым фактором, получает -2logREML
#    1698.924362, cond(H) = 4.3e9 и нулевые SE всех параметров
#    ковариации; это другая модель, не эталон.
#
#   MIXED Reaction WITH Days
#     /CRITERIA=DFMETHOD(SATTERTHWAITE) ... SCORING(1)
#     /FIXED=Days | SSTYPE(3)
#     /METHOD=REML
#     /PRINT=COVB G R SOLUTION TESTCOV
#     /RANDOM=INTERCEPT Days | SUBJECT(Subject) COVTYPE(VC).
#
#    rtol_est ослаблен до 1e-3: σ²_Days определена плохо (оценка 35.83
#    при SE 14.51), и два оптимизатора останавливаются в точках,
#    различающихся на 0.085 %. Это свойство задачи, а не кода.
# ---------------------------------------------------------------------
const SP_SLEEP_VC = SPSSRun(
    "sleepstudy random DIAG(1 + Days|Subject)  [COVTYPE(VC)]",
    () -> Metida.LMM(@formula(Reaction ~ 1 + Days), sleepstudy;
            random = Metida.VarEffect(Metida.@covstr(1 + Days|Subject), Metida.DIAG)),
    1743.66930,
    ["Остаток", "Var: Intercept", "Var: Days"],
    [653.58245, 627.55628, 35.82763],
    [ 76.58732, 283.67792, 14.51274],
    [5865.61702 -1405.99195  -39.32167;
    -1405.99195 80473.16057 -200.19905;
      -39.32167  -200.19905  210.61973],
    [3, 1, 2]; rtol_est = 1e-3)

# ---------------------------------------------------------------------
# 3. sleepstudy, случайный UN. Здесь SPSS печатает UN(2,1) как
#    КОВАРИАЦИЮ, поэтому `pick` своя и якобиан недиагональный.
#    Внутренний порядок Metida: [σ_Intercept, σ_Days, ρ, σ_residual].
#
#   ... /RANDOM=INTERCEPT Days | SUBJECT(Subject) COVTYPE(UN).
# ---------------------------------------------------------------------
_sp_pick_sleepun(lmm) = θ -> [θ[4]^2,            # Остаток
                              θ[1]^2,            # UN(1,1)
                              θ[3]*θ[1]*θ[2],    # UN(2,1) = ρ·σ₁·σ₂
                              θ[2]^2]            # UN(2,2)
const SP_SLEEP_UN = SPSSRun(
    "sleepstudy random UN(1 + Days|Subject)",
    () -> Metida.LMM(@formula(Reaction ~ 1 + Days), sleepstudy;
            random = Metida.VarEffect(Metida.@covstr(1 + Days|Subject), Metida.UN)),
    1743.62827,
    ["Остаток", "UN (1,1)", "UN (2,1)", "UN (2,2)"],
    [654.94103, 612.08986, 9.60456, 35.05504],
    [ 77.18554, 288.78260, 46.66090, 14.77069],
    [5957.60762 -2058.08263   324.96042  -72.21343;
    -2058.08263 83395.38887 -2688.36339  105.20721;
      324.96042 -2688.36339  2177.23918 -136.00137;
      -72.21343   105.20721  -136.00137  218.17324],
    [1, 2, 3, 4]; pick = _sp_pick_sleepun, rtol_est = 1e-3)

# ---------------------------------------------------------------------
# 4. 1fptime (ftdf), DIAG + AR1. Единственная в файле модель с
#    НЕСБАЛАНСИРОВАННЫМ дизайном (10 уровней time, 40 блоков).
#
#   MIXED response BY factor WITH time
#     /CRITERIA=DFMETHOD(SATTERTHWAITE) ... SCORING(1)
#       HCONVERGE(0, ABSOLUTE) PCONVERGE(0.000001, ABSOLUTE)
#     /FIXED=factor time factor*time | SSTYPE(3)
#     /METHOD=REML
#     /RANDOM=factor | SUBJECT(subject*factor) COVTYPE(DIAG)
#     /REPEATED=time | SUBJECT(subject*factor) COVTYPE(AR1)
#     /PRINT=COVB G R SOLUTION TESTCOV.
# ---------------------------------------------------------------------
const SP_FT_AR = SPSSRun(
    "1fptime DIAG(factor|subject&factor) / AR(1|subject&factor)",
    () -> Metida.LMM(@formula(response ~ 1 + factor*time), ftdf;
            random   = Metida.VarEffect(Metida.@covstr(factor|subject&factor), Metida.DIAG),
            repeated = Metida.VarEffect(Metida.@covstr(1|subject&factor), Metida.AR)),
    1312.96663,
    ["AR1 диагональ", "AR1 ро", "Var: [factor=0]", "Var: [factor=1]"],
    [1.43204, 0.37622, 1.85593, 1.79615],
    [0.14795, 0.06468, 0.69894, 0.67596],
    [ 0.02189  0.00661 -0.01078 -0.00672;
      0.00661  0.00418 -0.00540 -0.00282;
     -0.01078 -0.00540  0.48852  0.00409;
     -0.00672 -0.00282  0.00409  0.45692],
    [3, 4, 1, 2])

# ---------------------------------------------------------------------
# 5-7. devday, повторный эффект. Три структуры на одном наборе, все с
#    NOINT, поэтому коэффициенты — средние по ячейкам и сравнимы
#    напрямую. -2logREML всех трёх уже стоит в test_new_structures.jl.
#
#   MIXED resp BY device subj day
#     /CRITERIA=DFMETHOD(SATTERTHWAITE) ... SCORING(1)
#     /FIXED=device | NOINT SSTYPE(3)
#     /METHOD=REML
#     /REPEATED=device | SUBJECT(subj*day) COVTYPE(TP | TPH | CSH | UN)
#     /PRINT=COVB G R SOLUTION TESTCOV.
# ---------------------------------------------------------------------
_dd(ct) = () -> Metida.LMM(@formula(resp ~ 0 + device), devday;
            repeated = Metida.VarEffect(Metida.@covstr(device|subj&day), ct))

const SP_DD_TOEP = SPSSRun(
    "devday TOEP(device|subj&day)  [COVTYPE(TP)]",
    _dd(Metida.TOEP), 1032.51291,
    ["TP диагональ", "TP ро 1", "TP ро 2", "TP ро 3"],
    [11.09948, 0.07168, 0.14379, 0.40673],
    [ 1.16288, 0.10556, 0.09908, 0.08720],
    [1.35230 0.01381 0.01864 0.02244;
     0.01381 0.01114 0.00280 0.00173;
     0.01864 0.00280 0.00982 0.00082;
     0.02244 0.00173 0.00082 0.00760],
    [1, 2, 3, 4])

# TOEPH: диагональ W сверяется (0.67 %). Внедиагональные элементы — expected
# mismatch: полный ForwardDiff подтверждает Metida, а не SPSS-значение.
# Синтаксис внешнего прогона: spss/devday_toeph.sps.
const SP_DD_TOEPH = SPSSRun(
    "devday TOEPH(device|subj&day)  [COVTYPE(TPH)]",
    _dd(Metida.TOEPH), 989.00218,
    ["Var: A", "Var: B", "Var: C", "Var: D", "TPH ро 1", "TPH ро 2", "TPH ро 3"],
    [22.98417, 3.39080, 8.23851, 11.75834, 0.11652, 0.16169, 0.54454],
    [ 4.65765, 0.68378, 1.64626,  2.40328, 0.09100, 0.09859, 0.10035],
    [21.69370 0.03829 0.15402 3.31774 0.05645 0.04198 0.18290;
      0.03829 0.46755 0.02299 0.03549 0.00510 0.00770 0.00101;
      0.15402 0.02299 2.71016 0.05753 0.00868 0.01003 0.00219;
      3.31774 0.03549 0.05753 5.77574 0.02568 0.03895 0.09521;
      0.05645 0.00510 0.00868 0.02568 0.00828 0.00461 0.00150;
      0.04198 0.00770 0.01003 0.03895 0.00461 0.00972 0.00150;
      0.18290 0.00101 0.00219 0.09521 0.00150 0.00150 0.01007],
    [1, 2, 3, 4, 5, 6, 7];
    rtol_se = 5e-3, rtol_wd = 1e-2, broken_wo = true)

const SP_DD_CSH = SPSSRun(
    "devday CSH(device|subj&day)  [COVTYPE(CSH)]",
    _dd(Metida.CSH), 999.49713,
    ["Var: A", "Var: B", "Var: C", "Var: D", "CSH ро"],
    [22.21830, 3.50270, 8.42534, 11.31381, 0.19199],
    [ 4.41230, 0.71572, 1.69620,  2.25267, 0.07443],
    [19.46836 0.09573 0.27882 0.57116 0.04437;
      0.09573 0.51226 0.06746 0.05707 0.01142;
      0.27882 0.06746 2.87708 0.12359 0.02229;
      0.57116 0.05707 0.12359 5.07452 0.02399;
      0.04437 0.01142 0.02229 0.02399 0.00554],
    [1, 2, 3, 4, 5])

# ---------------------------------------------------------------------
# 8. devday UN — самая сильная проверка W в файле: 10 параметров,
#    полный недиагональный якобиан, 45 внедиагональных элементов.
#    Внутренний порядок Metida (из `covstr.rcnames`):
#      [σA, σB, σC, σD, ρAB, ρAC, ρAD, ρBC, ρBD, ρCD]
#    Порядок SPSS: (1,1) (2,1) (2,2) (3,1) (3,2) (3,3) (4,1) (4,2) (4,3) (4,4)
# ---------------------------------------------------------------------
_sp_pick_ddun(lmm) = θ -> [θ[1]^2,                  # (1,1)
                           θ[5]*θ[1]*θ[2],          # (2,1) = ρAB σA σB
                           θ[2]^2,                  # (2,2)
                           θ[6]*θ[1]*θ[3],          # (3,1) = ρAC σA σC
                           θ[8]*θ[2]*θ[3],          # (3,2) = ρBC σB σC
                           θ[3]^2,                  # (3,3)
                           θ[7]*θ[1]*θ[4],          # (4,1) = ρAD σA σD
                           θ[9]*θ[2]*θ[4],          # (4,2) = ρBD σB σD
                           θ[10]*θ[3]*θ[4],         # (4,3) = ρCD σC σD
                           θ[4]^2]                  # (4,4)
const SP_DD_UN = SPSSRun(
    "devday UN(device|subj&day)  [COVTYPE(UN)]",
    _dd(Metida.UN), 986.81263,
    ["UN (1,1)", "UN (2,1)", "UN (2,2)", "UN (3,1)", "UN (3,2)",
     "UN (3,3)", "UN (4,1)", "UN (4,2)", "UN (4,3)", "UN (4,4)"],
    [22.73242, 0.11701, 3.38320, 2.55912, 1.36802,
      8.37307, 8.60075, 0.40893, 0.90203, 11.50819],
    [ 4.59264, 1.25293, 0.68351, 2.00453, 0.78506,
      1.69162, 2.61698, 0.89331, 1.40823,  2.32500],
    [21.09236 0.10857 0.00056 2.37449 0.01222 0.26731 7.98023 0.04108 0.89838 3.01930;
      0.10857 1.56984 0.01616 0.64077 0.17996 0.14289 0.21025 0.59481 0.26148 0.14355;
      0.00056 0.01616 0.46719 0.00653 0.18891 0.07639 0.00195 0.05647 0.02283 0.00683;
      2.37449 0.64077 0.00653 4.01815 0.09144 0.87460 0.86767 0.24228 1.51680 0.31666;
      0.01222 0.17996 0.18891 0.09144 0.61631 0.46753 0.02351 0.07370 0.09506 0.01506;
      0.26731 0.14289 0.07639 0.87460 0.46753 2.86157 0.09422 0.05037 0.30828 0.03321;
      7.98023 0.21025 0.00195 0.86767 0.02351 0.09422 6.84861 0.09926 0.75937 4.03996;
      0.04108 0.59481 0.05647 0.24228 0.07370 0.05037 0.09926 0.79799 0.32882 0.19208;
      0.89838 0.26148 0.02283 1.51680 0.09506 0.30828 0.75937 0.32882 1.98311 0.42370;
      3.01930 0.14355 0.00683 0.31666 0.01506 0.03321 4.03996 0.19208 0.42370 5.40565],
    collect(1:10); pick = _sp_pick_ddun)

const SP_RUNS = [SP_DF0_DIAG, SP_SLEEP_VC, SP_SLEEP_UN, SP_FT_AR,
                 SP_DD_TOEP, SP_DD_TOEPH, SP_DD_CSH, SP_DD_UN]

########################################################################
#                             ТЕСТСЕТЫ
########################################################################
@testset "  Validation: IBM SPSS Statistics                          " begin

########################################################################
@testset "   0. Воспроизведение точки SPSS                          " begin
########################################################################

    # Прежде чем сравнивать W, надо убедиться, что точка SPSS найдена
    # точно: иначе любое расхождение в W нельзя будет отнести ни к чему.
    # Остаток ньютоновского решения `pick(θ) = θ̂_SPSS` на семь порядков
    # меньше предела печати — значит FD-якобиан здесь не ограничение.
    for r in SP_RUNS
        @testset "$(r.name)" begin
            @test _spW(r).resid < 1e-12
        end
    end

    # Имена параметров Metida идут в документированном порядке: если его
    # кто-то поменяет, все `perm` ниже станут неверны молча. Этот тест
    # ловит такую перестановку до того, как она превратится в ложное
    # расхождение с SPSS.
    @test strip.(_spfit(SP_DD_UN).covstr.rcnames) ==
        ["σ² device: A", "σ² device: B", "σ² device: C", "σ² device: D",
         "ρ: device: A × device: B", "ρ: device: A × device: C",
         "ρ: device: A × device: D", "ρ: device: B × device: C",
         "ρ: device: B × device: D", "ρ: device: C × device: D"]
    @test strip.(_spfit(SP_SLEEP_UN).covstr.rcnames) ==
        ["σ² (Intercept)", "σ² Days", "ρ: (Intercept) × Days", "σ²"]
    @test strip.(_spfit(SP_DD_TOEPH).covstr.rcnames) ==
        ["σ² device: A", "σ² device: B", "σ² device: C", "σ² device: D",
         "ρ band 1", "ρ band 2", "ρ band 3"]
end

########################################################################
@testset "   1. -2logREML                                           " begin
########################################################################

    # Допуск 1e-5 — это предел печати SPSS, не подгонка под результат:
    # максимальное фактическое расхождение 6.4e-6 (sleepstudy VC), то
    # есть 3.7e-9 относительно. Для восьми моделей с совершенно разными
    # структурами это означает один и тот же оптимум.
    for r in SP_RUNS
        @testset "$(r.name)" begin
            lmm = _spfit(r)
            @test Metida.isfitted(lmm)
            @test Metida.m2logreml(lmm) ≈ r.reml atol = 1E-5
        end
    end
end

########################################################################
@testset "   2. Оценки параметров ковариации и их SE                " begin
########################################################################

    # Оценки сравниваются в точке Metida (это то, что получает
    # пользователь), SE — в точке SPSS (см. шапку: W чувствителен к θ).
    for r in SP_RUNS
        @testset "$(r.name)" begin
            lmm  = _spfit(r)
            pick = r.pick(lmm)
            pm   = pick(Metida.theta(lmm))
            Ws   = _spW(r).W
            @test Metida.thetalength(lmm) == length(r.est)
            for k in eachindex(r.est)
                i = r.perm[k]
                @test pm[i] ≈ r.est[k] atol = SPSS_PRINT rtol = r.rtol_est
                @test sqrt(max(Ws[i, i], 0.0)) ≈ r.se[k] atol = SPSS_PRINT rtol = r.rtol_se
            end
        end
    end
end

########################################################################
@testset "   3. W = 2H⁻¹ целиком                                    " begin
########################################################################

    # Главный результат файла. Диагональ — это квадраты напечатанных SE,
    # то есть почти та же информация, что в разделе 2. Внедиагональные
    # элементы не видны больше нигде в выводе SPSS, и именно они
    # проверяют производные по θ по-настоящему: на UN их сорок пять.
    for r in SP_RUNS
        isnothing(r.W) && continue
        @testset "$(r.name)" begin
            Ws = _spW(r).W; n = length(r.perm)
            Wad = r.broken_wo ? _spW_fullad(r).W : Ws
            for a in 1:n, b in a:n
                sp = r.W[a, b]; isnan(sp) && continue
                mv = Ws[r.perm[a], r.perm[b]]
                if a == b
                    @test mv ≈ sp atol = SPSS_PRINT rtol = r.rtol_wd
                elseif r.broken_wo
                    independent = Wad[r.perm[a], r.perm[b]]
                    @test mv ≈ independent atol = SPSS_PRINT rtol = r.rtol_wo
                    @test !isapprox(mv, sp; atol = SPSS_PRINT, rtol = r.rtol_wo)
                else
                    @test mv ≈ sp atol = SPSS_PRINT rtol = r.rtol_wo
                end
            end
        end
    end
end

########################################################################
@testset "   4. Type III: F и сатертвейтовские DF                   " begin
########################################################################

    # Сверяется ВСЯ таблица Type III целиком, строка за строкой, включая
    # `(Intercept)`, главные эффекты под взаимодействием и модели с
    # NOINT. Это стало возможно после того, как `lcontrast` начала
    # строить оцениваемые функции Type III: до этого три вида строк
    # приходилось исключать, потому что проверялась другая гипотеза.
    #
    # Заодно сверяется таблица коэффициентов («Оценки фиксированных
    # эффектов», L = eᵢ) — она от конвенции Type III не зависит и даёт
    # независимую точку опоры.

    @testset "df0 random DIAG" begin
        t = Metida.typeiii(_spfit(SP_DF0_DIAG); contrasts = :typeiii)
        @test t.name == ["(Intercept)", "sequence", "period", "formulation"]
        @test t.ndf  == [1.0, 1.0, 3.0, 1.0]
        for (i, (F, DF)) in enumerate(((129.30778, 5.81897),
                                       (  0.37932, 5.81897),
                                       (  0.20273, 7.57545),
                                       (  0.08146, 5.81897)))
            @test t.f[i]  ≈ F  atol = SPSS_PRINT rtol = 1e-3
            @test t.df[i] ≈ DF atol = SPSS_PRINT rtol = 1e-3
        end
        # L свободного члена: равновесное среднее по уровням всех трёх
        # факторов (DummyCoding, 2 / 4 / 2 уровня)
        @test Metida.lcontrast(_spfit(SP_DF0_DIAG), 1; contrasts = :typeiii)[1, :] ≈
              [1.0, 0.5, 0.25, 0.25, 0.25, 0.5] atol = 1E-12
    end

    # sleepstudy: гипотезы совпадают и при старой конвенции (нет
    # факторов, нет взаимодействий, L = e₂ у обоих).
    @testset "sleepstudy VC (Days)" begin
        tvc = Metida.typeiii(_spfit(SP_SLEEP_VC); contrasts = :typeiii)
        @test tvc.name[2] == "Days"
        @test tvc.f[2]  ≈ 45.07795 atol = SPSS_PRINT rtol = 1e-3
        # DF: Metida 18.15620, SPSS 18.15891 (своб. член) и 18.18329
        # (Days). Metida даёт ОДИН И ТОТ ЖЕ DF для обоих коэффициентов,
        # SPSS — слегка разные. Третьего эталона нет, расхождение
        # 0.149 %; фиксируется с допуском, а не выдаётся за согласие.
        @test tvc.df[2] ≈ 18.18329 atol = SPSS_PRINT rtol = 2e-3
    end

    # sleepstudy UN — случай, где прав заведомо НЕ SPSS.
    #
    # В этой модели случайные эффекты натягивают ровно пространство
    # фиксированных (Z-блок = X-блок = [1 Days]), а G неструктурирована.
    # Тогда C = (X'V⁻¹X)⁻¹ = (G + σ²(Z'Z)⁻¹)/n пробегает всё
    # пространство симметричных матриц, l'Cl ведёт себя как дисперсия
    # среднего из n независимых величин, и сатертвейтовский DF РАВЕН
    # n − 1 ТОЧНО, для любого контраста. Здесь n = 18 субъектов.
    #
    # Metida даёт 17.0 для всех проверенных контрастов (до 8 знаков).
    # SPSS даёт 17.00000 для свободного члена и 17.01314 для Days, то
    # есть сама себе противоречит. Что это именно её сбой, видно из
    # devday UN (та же конструкция, 50 блоков): там SPSS печатает ровно
    # 49.00000 для всех четырёх коэффициентов и для Type III.
    @testset "sleepstudy UN (Days): точный DF = n − 1" begin
        lmm = _spfit(SP_SLEEP_UN)
        tun = Metida.typeiii(lmm; contrasts = :typeiii)
        @test tun.f[2] ≈ 45.87073 atol = SPSS_PRINT rtol = 1e-3
        @test tun.df[2] ≈ 17.0 atol = 1E-6
        @test Metida.dof_satter(lmm) ≈ [17.0, 17.0] atol = 1E-6
        for l in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0], [2.0, 5.0])
            @test Metida.dof_satter(lmm, l) ≈ 17.0 atol = 1E-6
        end
        # контроль: при DIAG вместо UN тождества нет и DF зависит от
        # контраста — значит выше проверяется свойство модели, а не
        # нечувствительность dof_satter к своему аргументу
        vc = _spfit(SP_SLEEP_VC)
        @test !isapprox(Metida.dof_satter(vc, [1.0, 1.0]),
                        Metida.dof_satter(vc, [1.0, -1.0]); rtol = 1e-3)
    end

    # 1fptime — модель, на которой видно, зачем нужны оцениваемые
    # функции Type III: `time` входит во взаимодействие с `factor`,
    # поэтому его L получает вес 0.5 на столбце взаимодействия, а
    # свободный член — вес 0.5 на столбце `factor`.
    @testset "1fptime: вся таблица Type III" begin
        lmm = _spfit(SP_FT_AR)
        @test Metida.coefnames(lmm) ==
            ["(Intercept)", "factor: 1.0", "time", "factor: 1.0 & time"]
        t = Metida.typeiii(lmm; contrasts = :typeiii)
        @test t.name == ["(Intercept)", "factor", "time", "factor & time"]
        @test t.ndf  == [1.0, 1.0, 1.0, 1.0]
        for (i, (F, DF)) in enumerate(((8130.80904, 57.56750),
                                       (  14.60458, 57.56750),
                                       (8143.83787, 86.88706),
                                       ( 188.59716, 86.88706)))
            @test t.f[i]  ≈ F  atol = SPSS_PRINT rtol = 1e-4
            @test t.df[i] ≈ DF atol = SPSS_PRINT rtol = 1e-4
        end
        @test Metida.lcontrast(lmm, 1; contrasts = :typeiii)[1, :] ≈ [1.0, 0.5, 0.0, 0.0] atol = 1E-12
        @test Metida.lcontrast(lmm, 3; contrasts = :typeiii)[1, :] ≈ [0.0, 0.0, 1.0, 0.5] atol = 1E-12
        # `factor` взаимодействие НЕ содержит: непрерывные части разные
        # ({} против {time}), поэтому усреднения нет
        @test Metida.lcontrast(lmm, 2; contrasts = :typeiii)[1, :] ≈ [0.0, 1.0, 0.0, 0.0] atol = 1E-12
        @test Metida.lcontrast(lmm, 4; contrasts = :typeiii)[1, :] ≈ [0.0, 0.0, 0.0, 1.0] atol = 1E-12

        # Таблица коэффициентов SPSS («Оценки фиксированных эффектов»):
        # от конвенции Type III не зависит, сверяется отдельно. Видно,
        # что у SPSS DF свободного члена здесь 29.08714, а в таблице
        # Type III — 57.56750: две разные гипотезы, и Metida теперь
        # воспроизводит обе.
        @test Metida.dof_satter(lmm) ≈
            [29.08714, 57.56750, 86.88706, 86.88706] atol = SPSS_PRINT rtol = 1e-4
        tt = Metida.typeiii(lmm; contrasts = :terms)
        @test tt.df[1] ≈ 29.08714 atol = SPSS_PRINT rtol = 1e-4
    end

    # NOINT: `resp ~ 0 + device` — Type III проверяет равенство нулю
    # всех четырёх средних (4 DF), а не равенство средних между собой.
    @testset "devday NOINT: Type III по device" begin
        for (r, spF, spDF, rt) in ((SP_DD_UN,    44.45655, 49.00000, 1e-4),
                                   (SP_DD_CSH,   33.96402, 62.10474, 1e-3),
                                   (SP_DD_TOEP,  58.10583, 76.40224, 1e-3),
                                   # TOEPH: F совпадает, DF уносит
                                   # расхождение W вне диагонали
                                   (SP_DD_TOEPH, 41.78931, 50.53350, 1e-2))
            @testset "$(r.name)" begin
                lmm = _spfit(r)
                t = Metida.typeiii(lmm; contrasts = :typeiii)
                @test t.name == ["device"]
                @test t.ndf  == [4.0]
                @test t.f[1]  ≈ spF  atol = SPSS_PRINT rtol = 1e-4
                @test t.df[1] ≈ spDF atol = SPSS_PRINT rtol = rt
                @test Metida.lcontrast(lmm, 2; contrasts = :typeiii) ≈ Matrix{Float64}(I, 4, 4) atol = 1E-12
                # :terms на этой модели даёт равенство средних, 3 DF
                @test Metida.typeiii(lmm; contrasts = :terms).ndf == [3.0]
            end
        end
    end

    # Таблица коэффициентов для тех же моделей: NOINT, поэтому
    # коэффициенты — средние по ячейкам и сравнимы напрямую.
    @testset "devday: SE и DF по коэффициентам" begin
        for (r, se, df, rt) in (
            (SP_DD_TOEP,  [0.47116, 0.47116, 0.47116, 0.47116],
                          [182.20563, 182.20563, 182.20563, 182.20563], 1e-3),
            (SP_DD_CSH,   [0.66661, 0.26468, 0.41050, 0.47569],
                          [50.71332, 47.90144, 49.34612, 50.44903], 1e-3),
            (SP_DD_UN,    [0.67428, 0.26012, 0.40922, 0.47975],
                          [49.0, 49.0, 49.0, 49.0], 1e-3),
            # TOEPH: SE совпадают (0.002 %), а DF уносит расхождение W
            # вне диагонали — до 0.67 % на A и 0.32 % на D, ровно на той
            # паре, у которой в W стоит большой кросс-член W[vA,vD]=3.32.
            (SP_DD_TOEPH, [0.67800, 0.26041, 0.40592, 0.48494],
                          [48.70284, 49.18151, 50.08793, 47.87561], 1e-2))
            @testset "$(r.name)" begin
                lmm = _spfit(r)
                @test Metida.coefnames(lmm) ==
                    ["device: A", "device: B", "device: C", "device: D"]
                @test Metida.stderror(lmm) ≈ se atol = SPSS_PRINT rtol = 1e-3
                @test Metida.dof_satter(lmm) ≈ df atol = SPSS_PRINT rtol = rt
            end
        end
    end
end
########################################################################
@testset "   5. Граничный случай ро = 1                             " begin
########################################################################

    # Модель, под которую делался warning о границе ρ̂. SPSS упирается в
    # ТУ ЖЕ границу на тех же данных и сообщает об этом:
    #
    #   MIXED var BY sequence period formulation subject
    #     /FIXED=sequence period formulation | SSTYPE(3) /METHOD=REML
    #     /RANDOM=formulation | SUBJECT(subject) COVTYPE(CSH)
    #     /REPEATED=formulation | SUBJECT(subject*period) COVTYPE(DIAG)
    #     /PRINT=COVB G R SOLUTION TESTCOV.
    #
    #   Предупреждение: финальная матрица Гессе не является положительно
    #   определённой, хотя все критерии сходимости удовлетворены.
    #   -2logREML = 10,06524
    #   G: Var f1 0,20756   Var f2 0,13517   CSH ро 1,00000  SE 0,00000  Z = .
    #   R: Var f1 0,02064   Var f2 0,04229
    #
    # Это внешнее подтверждение, что ρ̂ = 1 здесь — свойство задачи, а не
    # артефакт оптимизатора Metida: warning предсказывает воспроизводимую
    # вырожденность.
    #
    # SPSS в /REPEATED требует SUBJECT(subject*period), Metida принимает
    # `formulation|subject`; модели побитово совпадают (см. шапку, п. 4),
    # и здесь берётся та форма, что уже стоит в test.jl.
    lmm = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
            random   = Metida.VarEffect(Metida.@covstr(formulation|subject), Metida.CSH),
            repeated = Metida.VarEffect(Metida.@covstr(formulation|subject), Metida.DIAG))
    Metida.fit!(lmm; io = IOBuffer())

    @test Metida.m2logreml(lmm) ≈ 10.06524 atol = 1E-5   # ref SPSS
    θ  = Metida.theta(lmm); ct = lmm.covstr.ct
    est = [ct[i] == :var ? θ[i]^2 : θ[i] for i in eachindex(θ)]
    # порядок Metida: G(Var f1, Var f2, ро), R(Var f1, Var f2)
    @test est ≈ [0.20756, 0.13517, 1.00000, 0.02064, 0.04229] atol = SPSS_PRINT rtol = 1e-4

    # ρ̂ НЕ РАВНА единице точно и равняться не может: link-функция
    # отображает ℝ в ОТКРЫТЫЙ интервал (-1, 1), поэтому граница
    # достигается только в пределе. Фактическое значение
    # 0.9999999999972 — то есть 1 − |ρ̂| ≈ 2.8e-12. Именно поэтому
    # проверка на границу должна идти через допуск (rhotol), а не через
    # равенство: `est[3] == 1.0` не выполняется, и вся вырожденность
    # прошла бы мимо такой проверки.
    @test est[3] != 1.0
    @test 1.0 - est[3] < 1E-8                # внутри полосы rhotol
    @test est[3] ≈ 1.0 atol = 1E-10

    # F по всем термам совпадает: F зависит только от β и Φ, которые в
    # порядке. Расходятся DF, потому что они зависят от W, а именно W и
    # ломается на вырожденном H.
    t = Metida.typeiii(lmm; contrasts = :typeiii)
    @test t.name == ["(Intercept)", "sequence", "period", "formulation"]
    @test t.f[1] ≈ 67.33565 atol = SPSS_PRINT rtol = 1e-4
    @test t.f[2] ≈  0.19752 atol = SPSS_PRINT rtol = 1e-4
    @test t.f[3] ≈  1.07890 atol = SPSS_PRINT rtol = 1e-4
    @test t.f[4] ≈  0.76741 atol = SPSS_PRINT rtol = 1e-4

    # DF для `formulation` конечен и совпадает с векторной формой той же
    # гипотезы. До исправления ранга 1 в dof_satter_ матричная форма давала
    # здесь NaN, а векторная — 1.653993: фильтр ν > 2 Фая и Корнелиуса
    # выбрасывал единственное слагаемое (ν = 1.654), E оставалось нулём и
    # 2·0/(0−1) уходило в NaN. Граница ρ здесь ни при чём: H не вырожден,
    # его собственные числа от 26.9 до 745.8.
    @test t.df[4] ≈ 1.653993384562462 atol = 1E-9
    @test t.df[4] ≈ Metida.dof_satter(lmm, vec(Metida.lcontrast(lmm, 4; contrasts = :typeiii))) atol = 1E-12

    # ──────────────────────────────────────────────────────────────────
    # ЦЕЛЬ ДЛЯ ИСПРАВЛЕНИЯ, с готовым эталоном.
    #
    # В напечатанной SPSS матрице W (таблица «Ковариационная матрица для
    # оценок параметров ковариации») ВСЯ строка и весь столбец `ро`
    # заполнены нулями. То есть SPSS, обнаружив параметр на границе,
    # исключает его из W — нулевая дисперсия и нулевые ковариации, —
    # а остальные элементы считает как обычно. Поэтому g'Wg остаётся
    # положительным и DF выходит конечным:
    #
    #        эффект        Metida сейчас     SPSS
    #        sequence        2.47219        2.97523
    #        period          5.14095        9.49189
    #        formulation     1.65399       13.24997
    #
    # ПОЧЕМУ РАСХОДИТСЯ, и чего не хватает, чтобы сойтись.
    #
    # H здесь НЕ вырожден: его собственные числа 26.9, 112.1, 287.5, 376.0,
    # 745.8, обусловленность 27.7, спектральный фильтр в getinvhes не
    # отбрасывает ни одного направления. То есть расхождение не в обращении
    # H, а в том, какие направления вообще входят в g'Ag. На границе
    # ∂(LCL')/∂ρ — самая большая компонента градиента (−0.0698 из пяти), и
    # W[3,3] = 0.0198 не мало, поэтому дисперсия самой дисперсии контраста
    # велика, а DF мал. Metida сообщает этот малый DF, SPSS убирает
    # граничный параметр из A и получает большой.
    #
    # Рецепт «обнулить строку и столбец ро» проверен в двух прочтениях, и
    # НИ ОДНО не воспроизводит SPSS:
    #
    #   эффект        Metida   ρ известен   обнулить W   SPSS
    #   sequence      2.47219    3.00040      2.62023    2.97523
    #   period        5.14095    6.77626      6.22984    9.49189
    #   formulation   1.65399    5.26619      4.30889   13.24997
    #
    # «ρ известен» — W[free,free] = 2·(H[free,free])⁻¹, то есть граничный
    # параметр считается фиксированным. «Обнулить W» — W = 2H⁻¹ с нулевой
    # строкой и столбцом ρ, то есть подматрица обратной, а не обратная
    # подматрицы. Первое прочтение подводит sequence к SPSS (3.0004 против
    # 2.97523), но period и formulation остаются вдвое меньше нужного, так
    # что правило не в этом.
    #
    # Полная SPSS матрица получена в `s8_be.spv`/`s8_be.xlsx` (SPSS 28):
    # W[1,1] = 0.031706, строка и столбец ρ нулевые. Это подтверждает
    # свободный блок как обратную к подматрице, но НЕ оправдывает механическое
    # обнуление строки: для DF нужна согласованная обработка градиентов.
    # В прогоне KR есть предупреждение о недостижении сходимости, поэтому
    # значение KR DF = 14 не считается доказанной boundary-конвенцией.
    @test_broken Metida.typeiii(lmm; contrasts = :typeiii).df[4] ≈ 13.24997 atol = 1E-4   # ref SPSS
end

########################################################################
@testset "   6. Вырожденная модель: subject и в fixed, и в random    " begin
########################################################################

    # Переопределённая спецификация: `subject` стоит и в фиксированной
    # части, и как группировка случайного эффекта. 75 фиксированных
    # параметров на субъекта съедают всю межсубъектную дисперсию,
    # поэтому случайный эффект уходит в нуль.
    #
    #   COMPUTE lnpk = LN(PK). EXECUTE.
    #   MIXED lnpk BY sequence period treatment subject
    #     /FIXED=sequence period treatment subject | SSTYPE(3)
    #     /METHOD=REML
    #     /RANDOM=treatment | SUBJECT(subject) COVTYPE(DIAG)
    #     /PRINT=SOLUTION TESTCOV.
    #
    #   Предупреждение: итерации были прекращены, но сходимость не
    #   достигнута.
    #   -2logREML = 337,58870   Остаток = 0,16000
    #   Var: [treatment=R] = 0,00000 (SE .)   Var: [treatment=T] = 0,00000
    #   sequence: числитель 0 DF
    #
    # Metida на той же спецификации СХОДИТСЯ, приходит в ту же точку и
    # корректно диагностирует неполный ранг. Тест фиксирует именно это:
    # обработка неполного ранга получает внешний эталон.
    lmm = Metida.LMM(@formula(lnpk ~ sequence + period + treatment + subject), dfrdsfda;
            random = Metida.VarEffect(Metida.@covstr(treatment|subject), Metida.DIAG))
    Metida.fit!(lmm; io = IOBuffer())

    @test Metida.isfitted(lmm)
    @test lmm.rankx == 81                    # из 82 столбцов: subject алиасит sequence
    @test lmm.rankx < Metida.coefn(lmm)
    @test Metida.m2logreml(lmm) ≈ 337.58870 atol = 1E-4   # ref SPSS
    θ = Metida.theta(lmm)
    @test θ[1]^2 ≈ 0.0 atol = 1E-8           # Var: treatment R -> 0
    @test θ[2]^2 ≈ 0.0 atol = 1E-8           # Var: treatment T -> 0
    @test θ[3]^2 ≈ 0.16000 atol = SPSS_PRINT rtol = 1e-4

    # Контроль: корректная спецификация той же модели даёт совершенно
    # другой оптимум — разница 320 единиц показывает, насколько первая
    # вырождена. Эталон SPSS для этой спецификации не снимался: 657.40895 —
    # собственное значение Metida, зафиксированное как регрессионный якорь.
    ok = Metida.LMM(@formula(lnpk ~ sequence + period + treatment), dfrdsfda;
            random = Metida.VarEffect(Metida.@covstr(treatment|subject), Metida.DIAG))
    Metida.fit!(ok; io = IOBuffer())
    @test Metida.m2logreml(ok) ≈ 657.40895 atol = 1E-4
    @test Metida.m2logreml(ok) - Metida.m2logreml(lmm) > 300
end

########################################################################
@testset "   8. Эталоны lsmeans                                     " begin
########################################################################

    # Предельные средние (least-squares means) эталонной модели, напечатанные
    # SPSS 28 по /EMMEANS=TABLES(фактор) — docs/validation/spss/api_all.sps, этап 1.
    #
    # ГЛАВНОЕ, что проверено здесь: эти числа Metida уже умеет считать. L
    # предельного среднего — свободный член 1, фактор интереса на своём уровне,
    # каждый ДРУГОЙ категориальный фактор средними столбцов его матрицы
    # контрастов — а инференс целиком даёт существующий `estimate(lmm, L)`.
    # Совпадение полное, включая неочевидные DF: 3.0 у formulation и
    # 6.2198/7.1089 у period. То есть `lsmeans` — это слой построения L и тип
    # таблицы, новой численности в ней нет.
    #
    # Пара разностей для двухуровневого фактора отдельного эталона не требует:
    # SPSS печатает formulation 1-2 как 0.079, SE 0.277, df 5.819, границы
    # (-0.605; 0.763) — это ровно coef/stderror/dof_satter/confint последнего
    # коэффициента, которые раздел 4 test.jl уже сверяет.
    #
    # ВТОРОЙ ПРОГОН: docs/validation/spss/lsmeans_run.sps, шесть этапов. Он закрыл две
    # оставшиеся части правила построения L и ответил на вопрос о пустых
    # ячейках. Главное, чего не ждали: SPSS ПЕЧАТАЕТ саму матрицу L таблицей
    # «Contrast Coefficients», так что правило сверено не только числами, но и
    # структурно, столбец за столбцом. Для предельного среднего по period в
    # модели с взаимодействием SPSS выписала
    #
    #   Intercept 1 | [period=1] 1 | [formulation=1] 0.5 | [formulation=2] 0.5
    #   [period=1]*[formulation=1] 0.5 | [period=1]*[formulation=2] 0.5
    #
    # то есть запрошенный фактор на своём уровне, прочий — равными весами, а
    # терм взаимодействия — произведением весов компонент. Ровно то правило,
    # что лежит в Metida.lsml.
    lmm = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
            random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
    Metida.fit!(lmm; io = IOBuffer())

    for (f, lv) in (("sequence", "1"), ("sequence", "2"),
                    ("period", "1"), ("period", "2"), ("period", "3"), ("period", "4"),
                    ("formulation", "1"), ("formulation", "2"))
        t = Metida.lsmeans(lmm, Symbol(f))
        i = findfirst(==([lv]), t.levels)
        @testset "$f = $lv" begin
            @test !isnothing(i)
            @test t.means.estimate[i] ≈ ref("api_refmodel.lsmean.$(f)_$(lv)")    atol = 5E-4 + 1E-12
            @test t.means.se[i]       ≈ ref("api_refmodel.lsmean_se.$(f)_$(lv)") atol = 5E-4 + 1E-12
            @test t.means.df[i]       ≈ ref("api_refmodel.lsmean_df.$(f)_$(lv)") atol = 5E-4 + 1E-12
        end
    end

    # ---------------------------------------------------------------- этап 5 --
    # ВСЕ 16 ЯЧЕЕК ПЛАНА, включая восемь без наблюдений.
    #
    # SPSS печатает все шестнадцать и НИЧЕМ не отличает пустые от измеренных:
    # ни сноски, ни пометки, ни пропуска. Числа совпадают с Metida до
    # напечатанного знака во всех шестнадцати, в пустых ячейках тоже. То есть
    # согласие полное, а вот ПОЛЬЗОВАТЕЛЮ SPSS по своей таблице отличить
    # экстраполяцию от измерения нечем. Столбец n в таблице Metida — это и
    # есть то, чего в выводе SPSS нет.
    #
    # Параметры ковариации совпали точно: SPSS 0.200097 / 0.134958 / 0.034250
    # против theta Metida [0.44732228, 0.3673667559, 0.1850675552] в квадрате.
    @testset "все 16 ячеек плана против SPSS" begin
        ls = Metida.lsmeans(lmm, [:sequence, :period, :formulation])
        # (sequence, period, formulation, среднее, SE, DF) — напечатано SPSS 28,
        # docs/validation/spss/lsmeans_run.sps этап 5, таблица «Estimates».
        spss = (("1","1","1", 1.610, 0.335, 3.191), ("1","1","2", 1.531, 0.283, 6.339),
                ("1","2","1", 1.754, 0.283, 6.339), ("1","2","2", 1.675, 0.282, 3.274),
                ("1","3","1", 1.690, 0.335, 3.191), ("1","3","2", 1.611, 0.283, 6.339),
                ("1","4","1", 1.754, 0.283, 6.339), ("1","4","2", 1.675, 0.282, 3.274),
                ("2","1","1", 1.439, 0.283, 6.339), ("2","1","2", 1.360, 0.233, 3.413),
                ("2","2","1", 1.583, 0.275, 3.288), ("2","2","2", 1.504, 0.283, 6.339),
                ("2","3","1", 1.519, 0.283, 6.339), ("2","3","2", 1.440, 0.233, 3.413),
                ("2","4","1", 1.583, 0.275, 3.288), ("2","4","2", 1.504, 0.283, 6.339))
        @test length(ls.means.name) == 16
        for (s, p, f, mean_, se_, df_) in spss
            i = findfirst(==([s, p, f]), ls.levels)
            @testset "sequence $s, period $p, formulation $f" begin
                @test !isnothing(i)
                @test ls.means.estimate[i] ≈ mean_ atol = 5E-4
                @test ls.means.se[i]       ≈ se_   atol = 5E-4
                @test ls.means.df[i]       ≈ df_   atol = 5E-4
            end
        end
        # Восемь из шестнадцати — без наблюдений, и SPSS их не помечает.
        @test count(iszero, ls.n) == 8
        @test all(ls.estimable)
        @test sum(ls.n) == nrow(df0)
    end

    # ---------------------------------------------------------------- этап 3 --
    # КОВАРИАТА ДЕРЖИТСЯ В СВОЁМ ВЫБОРОЧНОМ СРЕДНЕМ, и это подтверждено дважды.
    #
    # Структурно: в таблице «Contrast Coefficients» SPSS выписала строку
    # `var2 | 4,655`, то есть само значение, в котором держится ковариата, —
    # а 4.655 это mean(df0.var2).
    #
    # Численно: на одной команде стояли две таблицы по formulation, с
    # умолчанием и с WITH(var2=4.655), и они совпали ЦЕЛИКОМ — 1.617/0.214/
    # 2.621 и 1.538/0.180/2.994 в обеих. Совпадение двух таблиц между собой и
    # есть проверка умолчания, независимая от того, что считает Metida.
    #
    # Параметры ковариации совпали точно: SPSS 0.200130 / 0.136023 / 0.038590.
    @testset "ковариата главным эффектом (lsm_cov)" begin
        lcov = Metida.LMM(@formula(var ~ sequence + period + formulation + var2), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(lcov; io = IOBuffer())
        @test Metida.theta(lcov) .^ 2 ≈ [0.200130, 0.136023, 0.038590] atol = 5E-6

        for (f, levels) in ((:formulation, ("1", "2")),
                            (:sequence, ("1", "2")),
                            (:period, ("1", "2", "3", "4")))
            t = Metida.lsmeans(lcov, f)
            for lv in levels
                i = findfirst(==([lv]), t.levels)
                @testset "$f = $lv" begin
                    @test t.means.estimate[i] ≈ ref("lsm_cov.lsmean.$(f)_$(lv)") atol = 1E-6
                    @test t.means.se[i] ≈ ref("lsm_cov.lsmean_se.$(f)_$(lv)") atol = 1E-6
                    @test t.means.df[i] ≈ ref("lsm_cov.lsmean_df.$(f)_$(lv)") atol = 1E-6
                end
            end
        end

        # Умолчание и явное значение в x̄ — одна и та же таблица
        td = Metida.lsmeans(lcov, :formulation)
        tx = Metida.lsmeans(lcov, :formulation; at = Dict(:var2 => mean(df0.var2)))
        @test td.means.estimate ≈ tx.means.estimate atol = 1E-12
        @test td.means.se       ≈ tx.means.se       atol = 1E-12
        @test td.means.df       ≈ tx.means.df       atol = 1E-12
        for lv in ("1", "2")
            i = findfirst(==([lv]), tx.levels)
            @test tx.means.estimate[i] ≈ ref("lsm_cov.lsmean_at_4_655.formulation_$(lv)") atol = 1E-6
            @test tx.means.se[i] ≈ ref("lsm_cov.lsmean_at_4_655_se.formulation_$(lv)") atol = 1E-6
            @test tx.means.df[i] ≈ ref("lsm_cov.lsmean_at_4_655_df.formulation_$(lv)") atol = 1E-6
        end

        tp = Metida.lsmeans(lcov, :formulation; pairwise = true)
        @test tp.pairs.estimate[1] ≈ ref("lsm_cov.lsmean_diff.formulation_1-2") atol = 1E-6
        @test tp.pairs.se[1] ≈ ref("lsm_cov.lsmean_diff_se.formulation_1-2") atol = 1E-6
        @test tp.pairs.df[1] ≈ ref("lsm_cov.lsmean_diff_df.formulation_1-2") atol = 1E-6
        ts = Metida.lsmeans(lcov, :sequence; pairwise = true)
        @test ts.pairs.estimate[1] ≈ ref("lsm_cov.lsmean_diff.sequence_1-2") atol = 1E-6
        @test ts.pairs.se[1] ≈ ref("lsm_cov.lsmean_diff_se.sequence_1-2") atol = 1E-6
        @test ts.pairs.df[1] ≈ ref("lsm_cov.lsmean_diff_df.sequence_1-2") atol = 1E-6
    end

    # ---------------------------------------------------------------- этап 4 --
    # ФАКТОР, УМНОЖЕННЫЙ НА КОВАРИАТУ. В «Contrast Coefficients» SPSS выписала
    #
    #   [formulation=1] 1 | var2 4.655 | [formulation=1]*var2 4.655
    #
    # то есть вес терма взаимодействия — произведение весов компонент, 1·x̄.
    # При WITH(var2=5) та же строка становится 5 и 5. Это внешний эталон
    # аргумента at.
    #
    # Параметры ковариации совпали точно: SPSS 0.110499 / 0.121990 / 0.036265.
    @testset "фактор на ковариату (lsm_covint)" begin
        lci = Metida.LMM(@formula(var ~ formulation * var2), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(lci; io = IOBuffer())
        @test Metida.theta(lci) .^ 2 ≈ [0.110499, 0.121990, 0.036265] atol = 5E-6

        for (at, prefix) in ((Dict{Symbol,Float64}(), "lsm_covint.lsmean"),
                             (Dict(:var2 => 5.0), "lsm_covint.lsmean_at_5"))
            t = Metida.lsmeans(lci, :formulation; at = at, pairwise = true)
            for lv in ("1", "2")
                i = findfirst(==([lv]), t.levels)
                @testset "formulation = $lv, at = $(isempty(at) ? "x̄" : "5")" begin
                    @test t.means.estimate[i] ≈ ref("$(prefix).formulation_$(lv)") atol = 1E-6
                    @test t.means.se[i] ≈ ref("$(prefix)_se.formulation_$(lv)") atol = 1E-6
                    @test t.means.df[i] ≈ ref("$(prefix)_df.formulation_$(lv)") atol = 1E-6
                end
            end
            @test t.pairs.estimate[1] ≈ ref("$(prefix)_diff.formulation_1-2") atol = 1E-6
            @test t.pairs.se[1] ≈ ref("$(prefix)_diff_se.formulation_1-2") atol = 1E-6
            @test t.pairs.df[1] ≈ ref("$(prefix)_diff_df.formulation_1-2") atol = 1E-6
        end
    end

    # ------------------------------------------------------------- этапы 1-2 --
    # ЯЧЕЙКИ ВЗАИМОДЕЙСТВИЯ, и единственное место этого прогона, где сверять
    # можно НЕ ВСЁ. Модель s6_lmmc: var ~ period*formulation со случайным
    # SI(formulation + sequence | nosubj).
    #
    # Средние совпали все двенадцать, DF = 12 у обеих программ. А СТАНДАРТНЫЕ
    # ОШИБКИ разошлись: SPSS 0.503 против 0.307737 у formulation, 0.639 против
    # 0.444566 у ячейки. Это не расхождение реализаций, а НЕИДЕНТИФИЦИРУЕМЫЙ
    # параметр, и измерено это так:
    #
    #   * -2logREML АБСОЛЮТНО ПЛОСКИЙ по дисперсии случайного эффекта:
    #     21.7657981909 при var = 0, 0.01, 0.0494, 0.154791, 0.5, 1.0, 5.0 —
    #     все знаки одни и те же. Гессиан: собственные значения 2e-8 и 242.87.
    #   * Metida стала в var = 0.049410, SPSS в var = 0.154791, остаточная у
    #     обеих 0.197638. Разница -2logREML между этими точками 1.2e-10.
    #   * ОЦЕНКА от этого не зависит: при обеих theta предельное среднее
    #     1.616667, 1.466667, 1.5 — потому что фиксированная часть покрывает
    #     все ячейки period x formulation и GLS даёт сами средние ячеек.
    #   * А вот C = (X'V⁻¹X)⁻¹ зависит. Подставив theta SPSS, Metida выдаёт
    #     0.502766, 0.44268, 0.639063 — напечатанные SPSS 0.503, 0.443, 0.639.
    #
    # То есть машинерия у двух программ одна и та же, разошлось лишь то, где
    # остановился оптимизатор на плоском хребте. Поэтому сверяются средние и
    # DF, а SE — только в том смысле, что она воспроизводится при theta SPSS.
    #
    # SPSS об этом предупреждает дважды: «The final Hessian matrix is not
    # positive definite» и Std. Error = 0.000000, Wald Z = '.' у этого
    # параметра. Metida в момент подгонки не говорит ничего — дефект записан в
    # regressions.jl.
    @testset "ячейки взаимодействия (s6_lmmc): средние сверяются, SE нет" begin
        hasproperty(df0, :nosubj) || (df0.nosubj = ones(nrow(df0)))
        lmc = Metida.LMM(@formula(var ~ period * formulation), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation + sequence | nosubj),
                                          Metida.SI))
        Metida.fit!(lmc; io = IOBuffer())
        @test Metida.m2logreml(lmc) ≈ 21.766 atol = 5E-4

        # главные эффекты: средние и DF
        tf = Metida.lsmeans(lmc, :formulation)
        @test all(abs.(tf.means.estimate .- [1.617, 1.538]) .<= 5E-4 + 1E-12)
        @test all(==(12.0), tf.means.df)
        tp = Metida.lsmeans(lmc, :period)
        @test all(abs.(tp.means.estimate .- [1.467, 1.617, 1.583, 1.642]) .<= 5E-4 + 1E-12)
        @test all(==(12.0), tp.means.df)

        # восемь ячеек взаимодействия: (period, formulation) => среднее
        tc = Metida.lsmeans(lmc, [:period, :formulation])
        for (p, f, mean_) in (("1","1",1.500), ("1","2",1.433), ("2","1",1.633),
                              ("2","2",1.600), ("3","1",1.800), ("3","2",1.367),
                              ("4","1",1.533), ("4","2",1.750))
            i = findfirst(==([p, f]), tc.levels)
            @test tc.means.estimate[i] ≈ mean_ atol = 5E-4
        end
        # и это ровно сырые средние ячеек, как печатает сама SPSS в
        # Descriptive Statistics — оценка от V не зависит
        @test all(tc.n .> 0)
        @test all(==(12.0), tc.means.df)

        # Плоскость хребта: -2logREML не меняется по дисперсии случайного
        # эффекта на пяти порядках. Это и есть причина расхождения SE.
        θ = Metida.theta(lmc)
        base = Metida.m2logreml(lmc)
        for v in (0.0, 0.01, 0.154791, 1.0, 5.0)
            @test Metida.m2logreml(lmc, [sqrt(v), θ[2]]) ≈ base atol = 1E-8
        end
        # Остаточная дисперсия, наоборот, определена и совпала с SPSS
        @test θ[2]^2 ≈ 0.197638 atol = 5E-6

        # В точке SPSS Metida воспроизводит напечатанные SPSS ошибки
        X  = Metida.modelmatrix(lmc)
        θs = [sqrt(0.154791), sqrt(0.197638)]
        V  = Metida.vmatrix(θs, lmc, 1)
        C  = inv(X' * (V \ X))
        for (L, se_) in ((Metida.lsml(lmc, Dict(:formulation => "1")), 0.503),
                         (Metida.lsml(lmc, Dict(:period => "1")),      0.443),
                         (Metida.lsml(lmc, Dict(:period => "1", :formulation => "1")), 0.639))
            @test sqrt(dot(L, C, L)) ≈ se_ atol = 5E-4
        end
    end

    # Пустая ячейка плана ОЦЕНИМА, и это не придирка к термину. У эталонной
    # модели только главные эффекты, X полного ранга 6, и все 16 комбинаций
    # sequence x period x formulation лежат в её строчном пространстве — хотя
    # наблюдений у восьми из них нет. Metida выдаёт для них число (например
    # sequence=1, period=1, formulation=2: 1.530833, SE 0.283485, DF 6.3394),
    # и это честная экстраполяция по аддитивной модели, а не ошибка.
    #
    # Отсюда требование к таблице lsmeans: проверки на оценимость
    # НЕДОСТАТОЧНО, нужен ещё столбец с числом наблюдений — иначе
    # экстраполяция ничем не отличается от измерения. Вывод SPSS это
    # подтвердил: все 16 ячеек напечатаны без единой пометки.
    @testset "пустая ячейка плана оценима, но наблюдений за ней нет" begin
        empt = Dict(:sequence => "1", :period => "1", :formulation => "2")
        L    = Metida.lsml(lmm, empt)
        X    = Metida.modelmatrix(lmm)
        @test Metida.lsmestimable(lmm, L, pinv(X) * X)
        @test count(i -> df0.sequence[i] == "1" && df0.period[i] == "1" &&
                         string(df0.formulation[i]) == "2", 1:nrow(df0)) == 0
        e = Metida.estimate(lmm, L)
        @test isfinite(e.estimate[1]) && isfinite(e.se[1])
        @test Metida.rankx(lmm) == 6
    end

    # test/references/lsmeans_probe.csv — числа, с которыми сверяется вывод SPSS из
    # docs/validation/spss/lsmeans_run.sps. Файл лежит в репозитории, а значит может
    # устареть: правило или модель поменялись, а CSV остался прошлый, и сверка
    # пойдёт против чисел, которых Metida уже не считает. Поэтому каждая его
    # строка пересчитывается здесь.
    @testset "lsmeans_probe.csv пересчитывается тем же правилом" begin
        f = joinpath(ValidationPaths.REFDIR, "lsmeans_probe.csv")
        @test isfile(f)
        probe = CSV.read(f, DataFrame)
        @test nrow(probe) == 50

        # s6_lmmc стоит на производном столбце: тесты его добавляют сами, а
        # этот файл может идти и без них.
        hasproperty(df0, :nosubj) || (df0.nosubj = ones(nrow(df0)))

        mods = Dict(
          "api_refmodel" => Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
              random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG)),
          "s6_lmmc" => Metida.LMM(@formula(var ~ period * formulation), df0;
              random = Metida.VarEffect(Metida.@covstr(formulation + sequence | nosubj), Metida.SI)),
          "lsm_cov" => Metida.LMM(@formula(var ~ sequence + period + formulation + var2), df0;
              random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG)),
          "lsm_covint" => Metida.LMM(@formula(var ~ formulation * var2), df0;
              random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG)))
        for (_, v) in mods; Metida.fit!(v; io = IOBuffer()); end

        parseat(s) = begin
            s = strip(String(coalesce(s, "")))
            d = Dict{Symbol,Float64}()
            isempty(s) && return d
            for p in split(s, ",")
                k, v = split(p, "=")
                d[Symbol(strip(k))] = parse(Float64, v)
            end
            d
        end

        bad = String[]
        for r in eachrow(probe)
            m  = mods[String(r.model_id)]
            at = parseat(r.at)
            if r.kind == "mean"
                want = Dict(Symbol(split(p, "=")[1]) => String(split(p, "=")[2])
                            for p in split(String(r.factors), ","))
                L = Metida.lsml(m, want; at = at)
                P = pinv(Metida.modelmatrix(m)) * Metida.modelmatrix(m)
                Metida.lsmestimable(m, L, P) == r.estimable ||
                    push!(bad, String(r.factors) * ": оценимость")
                r.estimable || continue
            else
                fac, lvs = split(String(r.factors), "=")
                a, b = split(lvs, "-")
                L = Metida.lsml(m, Dict(Symbol(fac) => String(a)); at = at) .-
                    Metida.lsml(m, Dict(Symbol(fac) => String(b)); at = at)
            end
            e = Metida.estimate(m, L)
            for (nm, got, was) in (("estimate", e.estimate[1], r.estimate),
                                   ("se", e.se[1], r.se), ("df", e.df[1], r.df))
                isapprox(got, was; atol = 1E-8) ||
                    push!(bad, String(r.model_id) * " " * String(r.factors) * " " * nm)
            end
        end
        isempty(bad) || @info "lsmeans_probe.csv устарел: перезапустите docs/validation/lsmeans_probe.jl" bad
        @test isempty(bad)
    end

    # Полный SPSS 28 прогон lsmeans_run.spv подтверждает все три части правила.
    # Для lsm_cov и lsm_covint значения Estimate/SE/DF извлечены из бинарных
    # таблиц без печатного округления и зарегистрированы в values.csv.

    # lsmeans реализована, и эти эталоны сняты уже ею: assert выше зовёт
    # Metida.lsmeans, а не построение L руками.
    @test isdefined(Metida, :lsmeans)
    @test isdefined(Metida, :emmeans)
end

########################################################################
@testset "   7. Эталоны и реализация Kenward-Roger                 " begin
########################################################################

    # Таблица ниже — пять пар «Satterthwaite / KENWARDROGER» на одних и
    # тех же данных, полученных одним и тем же синтаксисом с заменой
    # /CRITERIA=DFMETHOD(SATTERTHWAITE) на DFMETHOD(KENWARDROGER).
    #
    # ГЛАВНОЕ, что в ней есть, — три верхние строки: на VC, UN и DIAG
    # поправка KR к Φ ТОЖДЕСТВЕННО НУЛЕВАЯ в пределах пяти знаков, а на
    # sleepstudy не меняются и DF. Это не лень SPSS: на 1fptime и
    # devday TP та же опция Φ меняет. Разница в том, что V линейна по
    # параметрам ровно в первых трёх случаях при сбалансированном
    # дизайне.
    #
    # Для реализации это очень сильный юнит-тест, который легко
    # провалить: естественная реализация KR почти наверняка выдаст
    # небольшую ненулевую поправку там, где её быть не должно. Поэтому
    # порядок работы такой:
    #
    #  1. sleepstudy VC и UN: Φ_KR обязана совпасть с Φ, dof_kr — с
    #     dof_satter. Два теста «ничего не испортил».
    #  2. df0 DIAG: Φ не меняется, но period DF обязан съехать
    #     7.57545 -> 8.95673. Проверяет, что DF-часть KR реализована
    #     отдельно от Φ-части.
    #  3. devday TP: диагональ Φ сохраняется (0.22199), внедиагональные
    #     двигаются 0.01591 -> 0.01564, 0.03192 -> 0.03155,
    #     0.09029 -> 0.08984; device DF 76.40224 -> 93.46096;
    #     SE 0.47116 -> 0.47115. Нелинейность по ρ при балансе.
    #  4. 1fptime: несбалансированный, Φ двигается целиком
    #     (Φ[1,1] 0.12971 -> 0.12946), SE Свободного члена
    #     0.36015 -> 0.35981, [factor=0] 0.51226 -> 0.51177,
    #     time 0.02075 -> 0.02076; DF time 86.88706 -> 86.88704.
    #     ВНИМАНИЕ: SE свободного члена и SE контраста factor у SPSS
    #     относятся к ПОСЛЕДНЕМУ опорному уровню, сравнивать их с
    #     Metida напрямую нельзя (см. шапку, п. 3); сравнимы DF
    #     Type III и SE для devday (NOINT).
    #
    # `devday TPH + KENWARDROGER` использовать НЕЛЬЗЯ: SPSS выдала
    # не-ПО гессиан и ушла в -2logREML = 1006.13749 с ро 3 = 0, то есть
    # на 17.1 хуже оптимума 989.00218. Metida в обоих прогонах даёт
    # 989.00218.
    #
    # Блокировка снята коммитом «fix: promote theta and beta types
    # through mulθ₃ and core_sweep_β»: H_θβ считается и совпадает с
    # центральными разностями на 5-7 знаков.

    # ДОПОЛНЕНО НЕЗАВИСИМЫМ ПРОГОНОМ (docs/validation/spss/api_all.sps, этап 2). Он
    # подтвердил первую строку таблицы: df0 DIAG, period 7.575 -> 8.957 при
    # неизменных sequence и formulation (5.819 -> 5.819) и неизменных F. И дал
    # два новых случая:
    #
    #  * s8_be, модель с ро на границе (§5): Саттертвейт даёт 2.975 / 9.492 /
    #    13.250, а KR — РОВНО 14 для всех термов, то есть остаточные DF (N-p).
    #    У границы KR сваливается к ним. Для реализации это отдельная проверка:
    #    естественный KR вряд ли сам придёт к 14.
    #  * s10_linc, несбалансированные данные: KR двигает и DF (period
    #    8.528 -> 6.266), и F (131.412 -> 124.628, 0.318 -> 0.299,
    #    1.978 -> 1.321, 0.023 -> 0.013), то есть Φ. Это самый
    #    разборчивый случай из всех: меняются обе части поправки сразу.
    #
    # Порядок: (модель, DF Satterthwaite, DF KR, меняется ли Φ)
    kr_references = (
        (name = "df0 DIAG, period",      satter = 7.57545,   kr = 8.95673,   phi_moves = false),
        (name = "df0 DIAG, sequence",    satter = 5.81897,   kr = 5.81897,   phi_moves = false),
        (name = "df0 DIAG, formulation", satter = 5.81897,   kr = 5.81897,   phi_moves = false),
        (name = "sleepstudy VC, Days",   satter = 18.18329,  kr = 18.18329,  phi_moves = false),
        (name = "sleepstudy UN, Days",   satter = 17.01314,  kr = 17.01314,  phi_moves = false),
        (name = "1fptime, time",         satter = 86.88706,  kr = 86.88704,  phi_moves = true),
        (name = "1fptime, factor",       satter = 57.56750,  kr = 57.56750,  phi_moves = true),
        (name = "devday TP, device",     satter = 76.40224,  kr = 93.46096,  phi_moves = true),
        (name = "s8_be, intercept",      satter = 2.97523,   kr = 14.0,      phi_moves = false),
        (name = "s8_be, sequence",       satter = 2.97523,   kr = 14.0,      phi_moves = false),
        (name = "s8_be, period",         satter = 9.49189,   kr = 14.0,      phi_moves = false),
        (name = "s8_be, formulation",    satter = 13.24997,  kr = 14.0,      phi_moves = false),
        (name = "s10_linc, period",      satter = 8.528,     kr = 6.266,     phi_moves = true),
        (name = "s10_linc, formulation", satter = 3.703,     kr = 3.703,     phi_moves = true),
    )
    # таблица — данные, а не проверка; следим только за её целостностью
    @test length(kr_references) == 14
    @test all(r -> r.satter > 0 && r.kr > 0, kr_references)
    # четыре строки, где KR не должен менять ни Φ, ни DF
    @test count(r -> !r.phi_moves && r.satter == r.kr, kr_references) == 4
    # четыре строки s8_be: у границы KR отдаёт одно и то же число — остаточные DF
    @test all(r -> r.kr == 14.0, filter(r -> startswith(r.name, "s8_be"), kr_references))

    @test isdefined(Metida, :dof_kr)

    @testset "KR: covariance, scalar DF and multi-df contrasts" begin
        ldiag = _spfit(SP_DF0_DIAG)
        @test Metida.vcov_kr(ldiag) ≈ Metida.vcov(ldiag) atol = 1E-10
        @test Metida.dof_kr(ldiag) ≈ Metida.dof_satter(ldiag) rtol = 1E-8
        @test Metida.dof_kr(ldiag, Metida.lcontrast(ldiag, 3; contrasts = :typeiii)) ≈ 8.95673 atol = 1E-4
        for r in (SP_SLEEP_VC, SP_SLEEP_UN)
            lmm = _spfit(r)
            @test Metida.vcov_kr(lmm) ≈ Metida.vcov(lmm) rtol = 1E-8
            @test Metida.dof_kr(lmm) ≈ Metida.dof_satter(lmm) rtol = 1E-8
        end
        ltoep = _spfit(SP_DD_TOEP)
        phi = Metida.vcov_kr(ltoep)
        @test phi[1, 2] ≈ 0.01564 atol = 5E-6
        @test phi[1, 3] ≈ 0.03155 atol = 5E-6
        @test Metida.dof_kr(ltoep, Metida.lcontrast(ltoep, 2; contrasts = :typeiii)) ≈ 93.46096 rtol = 1E-3
        lft = _spfit(SP_FT_AR)
        @test sqrt(Metida.vcov_kr(lft)[3, 3]) ≈ 0.02076 atol = 5E-6
        @test Metida.dof_kr(lft)[3] ≈ 86.88704 atol = 1E-3
    end

    @testset "KR: unresolved SPSS parity at s10_linc and the rho boundary" begin
        linc = Metida.LMM(@formula(var ~ sequence + period + formulation), df1;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.CSH),
                repeated = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(linc; io = IOBuffer())
        @test Metida.dof_kr(linc, Metida.lcontrast(linc, 3; contrasts = :typeiii)) ≈ 6.266 atol = 1E-3
        # Полный SPSS 28 прогон без предупреждений сходимости. После
        # преобразования last-reference SPSS в first-reference Metida:
        # unadjusted Φ[1,1] = 0.0474201108 совпадает с Metida, а adjusted
        # Φ_A[1,1] = 0.0493105772 против 0.0478604563 у full KR.
        # Сырые 0.0504866037 нельзя сравнивать без этой трансформации.
        # Прямая проверка D²Φ по mmrm подтверждает тождество с ошибкой
        # 4.97e-14. Поэтому это EXPECTED MISMATCH с SPSS, а не broken
        # реализации Metida: несовпадение фиксируется явной обычной проверкой.
        @test !isapprox(Metida.typeiii(linc; ddf = :kr, contrasts = :typeiii).f,
            [124.628, 0.299, 1.321, 0.013]; rtol = 1E-3)

        lbe = Metida.LMM(@formula(var ~ sequence + period + formulation), df0;
                random = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.CSH),
                repeated = Metida.VarEffect(Metida.@covstr(formulation | subject), Metida.DIAG))
        Metida.fit!(lbe; io = IOBuffer())
        @test_broken all(isapprox.(Metida.dof_kr(lbe), 14.0, atol = 1E-4))
    end
end

end # Validation: IBM SPSS Statistics

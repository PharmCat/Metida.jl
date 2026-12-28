################################################################################
# Матрица трассируемости: что проверяется, где и против какого эталона.
#
# Извлекается из исходников тестов. Для каждого публичного имени, структуры
# ковариации, набора данных и выводимой величины собирается список секций, где
# значение сверяется с ВНЕШНИМ эталоном, и отдельно - где имя лишь участвует в
# прогоне. Разница между этими двумя утверждениями и есть смысл матрицы.
#
# Внешнее сравнение опознается по носителю эталона в тексте утверждения:
# константе допуска (SPSS_ATOL, SPSS_PRINT), полю эталонной записи (r.reml,
# r.est, r.se), эталонному вектору (remlsrb, lci) или метке `# SPSS` там, где
# эталон стоит литералом (`# ref SPSS`). Метка обязательна: без нее литерал
# неотличим от собственного ожидаемого значения Metida.
#
# Запуск (пути - из ValidationPaths, paths.jl рядом):
#   julia --project=docs docs/validation/traceability.jl
#       # markdown в docs/validation/output/traceability.md (OUTDIR)
#   julia --project=docs docs/validation/traceability.jl --print   # на stdout
#   julia --project=docs docs/validation/traceability.jl --write
#       # в docs/src/traceability.md (Documenter, только явный --write)
#   julia --project=docs docs/validation/traceability.jl --raw     # по именам: все тестсеты
################################################################################

using Metida

if !isdefined(@__MODULE__, :ValidationPaths)
    include(joinpath(@__DIR__, "paths.jl"))
end
using .ValidationPaths

# функциональные исходники - из test/, валидационные - из этого каталога
srcdir(F) = F.kind == :val ? ValidationPaths.ROOT : ValidationPaths.TEST_ROOT

# род файла, короткая метка и носители внешнего эталона с названием эталона
const FILES = [
    (f = "test.jl",                 tag = "test",     kind = :func, refs = []),
    (f = "test_acov_band_block.jl", tag = "acov",     kind = :func, refs = []),
    (f = "test_rtoe.jl",  tag = "newstr",   kind = :func, refs = []),
    (f = "regressions.jl",          tag = "regr",     kind = :func, refs = []),
    (f = "validation_mm.jl",        tag = "val-mm",   kind = :val,
     refs = [(["SPSS_ATOL", "# ref SPSS"], "IBM SPSS"),
             (["MM_ATOL", "objective(", "fixef(", "nobs(mm)", "mm.σ", "mm.σs"], "MixedModels.jl")]),
    (f = "validation_be.jl",        tag = "val-be",   kind = :val,
     refs = [(["REMLS_REF_B", "REMLS_REF_C"], "IBM SPSS"),
             (["PUBLISHED_LCI", "PUBLISHED_UCI"], "Schütz et al. 2020")]),
    (f = "validation_spss.jl",      tag = "val-spss", kind = :val,
     refs = [(["SPSS_PRINT", "r.reml", "r.est", "r.se", "r.W", "spF", "spDF",
               "# ref SPSS", ".lsmean."], "IBM SPSS")]),
]

const STRUCTS = ["SI","DIAG","CS","CSH","AR","ARH","ARMA","TOEP","TOEPP","TOEPH","TOEPHP",
                 "UN","ACOV","BAND","SWC","SPEXP","SPPOW","SPGAU","SPEXPD","SPPOWD","SPGAUD"]

# длинные имена конструкторов: алиас -> короткое имя
const ALIAS = Dict(
    "ScaledIdentity" => "SI", "Diag" => "DIAG", "CompoundSymmetry" => "CS",
    "HeterogeneousCompoundSymmetry" => "CSH", "Autoregressive" => "AR",
    "HeterogeneousAutoregressive" => "ARH", "AutoregressiveMovingAverage" => "ARMA",
    "Toeplitz" => "TOEP", "HeterogeneousToeplitz" => "TOEPH", "Unstructured" => "UN",
    "ScaledWeightedCov" => "SWC", "SpatialExponential" => "SPEXP",
    "SpatialPower" => "SPPOW", "SpatialGaussian" => "SPGAU",
    "ToeplitzParameterized" => "TOEPP", "HeterogeneousToeplitzParameterized" => "TOEPHP")

const DATASETS = ["devday", "df0", "df0m", "df1", "dfrds", "dfrdsfda", "ftdf", "ftdf2",
                  "ftdf3", "rep_missing", "sleepstudy", "spatdf"]

# поля, за которыми стоит та же величина, что за функцией: в тестах читают и так
const FIELDALIAS = Dict("m2logreml" => ["result.reml"], "rankx" => [".rankx"])

# имена, которые ищутся только в форме вызова: иначе совпадают со столбцом
# данных в @formula или с другим именем (fit против fit!)
callform(n) = startswith(n, "@") ||
    (isdefined(Metida, Symbol(n)) &&
     (getfield(Metida, Symbol(n)) isa Function || Symbol(n) in (:LMM, :MILMM, :VarEffect)))

# ключевые слова fit! читаются из самого src/fit.jl, чтобы новый параметр не
# пропал из матрицы молча; прочие опции - у своих точек входа
fitkeywords() = unique([m.captures[1] for m in
    eachmatch(r":(\w+)\s*∈\s*kwkeys", read(joinpath(ValidationPaths.PROJECT_ROOT,
        "src", "fit.jl"), String))])

const OTHEROPTIONS = [
    ("random",    "`LMM`",                            String[]),
    ("repeated",  "`LMM`",                            String[]),
    ("wts",       "`LMM`",                            String[]),
    ("contrasts", "`typeiii`, `lcontrast`",           ["typeiii", "lcontrast"]),
    ("ddf",       "`confint`, `typeiii`, `contrast`", ["confint", "typeiii", "contrast"]),
    ("level",     "`confint`",                        ["confint"]),
    ("method",    "`confint` of a bootstrap result",  ["confint"]),
    ("n",         "`bootstrap`",                      ["bootstrap"]),
    ("double",    "`bootstrap`",                      ["bootstrap"]),
    ("rng",       "`bootstrap`",                      ["bootstrap"]),
    ("outer",     "`calibrated_bootstrap`",           ["calibrated_bootstrap"]),
    ("inner",     "`calibrated_bootstrap`",           ["calibrated_bootstrap"]),
    ("maxiter",   "`indirect_bootstrap`",             ["indirect_bootstrap"]),
    ("rtol",      "`indirect_bootstrap`",             ["indirect_bootstrap"]),
    ("method",    "`impute`",                         ["impute"]),
    ("burnin",    "`impute`",                         ["impute"]),
    ("maxit",     "`impute`",                         ["impute"]),
    ("thin",      "`impute`",                         ["impute"]),
    ("predictors", "`impute`",                        ["impute"]),
]

# выводимые величины: имя в таблице => что искать, и, где имени в коде нет,
# регулярное выражение по имени тестсета
const QUANTITIES = [
    ("-2logREML"                  , ["m2logreml", "logreml"],                 nothing),
    ("log ML and -2logML"          , ["logml", "m2logml", "loglikelihood"],    nothing),
    ("Covariance parameters θ"    , ["theta"],   r"Воспроизведение точки|Оценки параметров ковариации"),
    ("SE of covariance parameters", String[],    r"Оценки параметров ковариации"),
    ("W = 2H⁻¹"                   , ["_spW"],                                 r"W = 2H"),
    ("Fixed effects β"            , ["coef"],                                 nothing),
    ("SE and vcov of β"            , ["stderror", "vcov"],                     nothing),
    ("Confidence interval for β"  , ["confint"],                              nothing),
    ("Satterthwaite DF"           , ["dof_satter"],                           nothing),
    ("Containment DF"             , ["dof_contain"],                          nothing),
    ("Type III F"                 , ["typeiii"],                              nothing),
    ("Contrasts and estimable fn." , ["contrast", "lcontrast", "estimate"],    nothing),
    ("Least-squares means (§8)"   , ["lsmeans", "emmeans"],
     r"lsmeans|\blsm_"),
    ("Information criteria"       , ["aic", "bic", "aicc", "caic"],           nothing),
    ("G matrix"                   , ["gmatrix"],                              nothing),
    ("R matrix"                   , ["rmatrix"],                              nothing),
    ("V matrix"                   , ["vmatrix", "vmatrix!"],                  nothing),
    ("Random effects (BLUP)"      , ["raneff", "raneff_table", "g_shrinkage"],   nothing),
    ("Predictions and residuals"  , ["predict", "residuals"],                    nothing),
    ("Model dimensions"           , ["nobs", "dof", "dof_residual", "rankx", "nblocks", "thetalength"], nothing),
    ("Simulation and bootstrap"    , ["bootstrap", "rand", "rand!"],           nothing),
    ("Multiple imputation"        , ["MILMM", "milmm", "miboot"],             nothing),
]

#-------------------------------------------------------------------------------
# подготовка исходника: строки как есть и строки без комментариев и строковых
# литералов. Второе нужно, чтобы прозу в кавычках и закомментированные блоки не
# считать кодом; первое - чтобы читать метки `# SPSS` и имена тестсетов.
#-------------------------------------------------------------------------------

function prep(path)
    raw  = readlines(path)
    code = similar(raw)
    inblock = false      # внутри #= ... =#
    instr   = false      # внутри многострочного строкового литерала
    for (i, l) in enumerate(raw)
        s = l
        if inblock
            j = findfirst("=#", s)
            j === nothing && (code[i] = ""; continue)
            s = " "^(last(j)) * s[last(j)+1:end]; inblock = false
        end
        while (j = findfirst("#=", s)) !== nothing
            k = findnext("=#", s, last(j))
            if k === nothing
                s = s[1:first(j)-1]; inblock = true; break
            end
            s = s[1:first(j)-1] * " " * s[last(k)+1:end]
        end
        if instr
            j = findfirst('"', s)
            j === nothing && (code[i] = ""; continue)
            s = " "^j * s[nextind(s, j):end]; instr = false
        end
        # содержимое строковых литералов на строке вырезается; незакрытая
        # кавычка открывает многострочный литерал
        out = IOBuffer(); q = false
        for (p, c) in enumerate(s)
            if c == '"' && (p == 1 || s[prevind(s, p)] != '\\')
                q = !q; print(out, '"')
            elseif c == '#' && !q
                break
            else
                print(out, q ? ' ' : c)
            end
        end
        instr = q
        code[i] = String(take!(out))
    end
    (raw = raw, code = code)
end

const SRC = Dict(F.f => prep(joinpath(srcdir(F), F.f)) for F in FILES)

#-------------------------------------------------------------------------------
# тестсеты и спаны утверждений
#-------------------------------------------------------------------------------

function testsets(lines)
    out, stack, depth = Any[], Any[], 0
    ind(l) = something(findfirst(!isequal(' '), l), 1) - 1
    for (i, l) in enumerate(lines)
        m = match(r"@testset\s+\"([^\"]*)\"", l)
        if m !== nothing
            push!(stack, (name = strip(m.captures[1]), from = i, depth = depth))
            depth += 1
        elseif occursin(r"^\s*end\s*(#.*)?$", l) && !isempty(stack) &&
               ind(l) == ind(lines[stack[end].from])
            t = pop!(stack); depth -= 1
            push!(out, (name = t.name, from = t.from, to = i, depth = t.depth))
        end
    end
    for t in stack
        push!(out, (name = t.name, from = t.from, to = length(lines), depth = t.depth))
    end
    sort(out, by = x -> x.from)
end

balance(s) = count(c -> c in "([", s) - count(c -> c in ")]", s)

function assertspans(code)
    spans = Tuple{Int,Int,Bool}[]
    i = 1
    while i <= length(code)
        # Проверки записываются либо макросами Test (@test, @test_throws, …),
        # либо журналирующими формами из references.jl (@refcheck, @refrel,
        # @refprop, @refnowarn, @refwarn, @refthrows). Учитывать надо и те, и
        # другие, иначе перевод раздела на журнал вычеркивает его проверки из
        # матрицы прослеживаемости.
        m = match(r"@(?:test(?:_[a-z]+)?|ref(?:check|rel|prop|nowarn|warn|throws))\b", code[i])
        if m !== nothing
            b = balance(code[i]); j = i
            while b > 0 && j < length(code)
                j += 1; b += balance(code[j])
            end
            push!(spans, (i, j, occursin("@test_broken", code[i]))); i = j + 1
        else
            i += 1
        end
    end
    spans
end

secof(name) = (m = match(r"^\s*(?:MM\s+)?(\d+)\s*[.:]", name);
               m === nothing ? -1 : parse(Int, m.captures[1]))

#-------------------------------------------------------------------------------
# поиск имен
#-------------------------------------------------------------------------------

esc_re(w) = replace(w, r"([!(){}\[\].*+?^$|\\])" => s"\\\1")
word(w) = Regex("(?<![A-Za-z0-9_.])(?:Metida\\.)?" * esc_re(w) *
                (endswith(w, "(") ? "" : "(?![A-Za-z0-9_!])"))
plain(w) = Regex(esc_re(w))

const QUALIFIED = Set(["fit"])          # bare fit( - это MixedModels.jl

function patterns(n)
    ps = Regex[n in QUALIFIED ? Regex("Metida\\." * esc_re(n) * "\\(") :
               callform(n) ? word(n * "(") : word(n)]
    for a in get(FIELDALIAS, n, String[]); push!(ps, plain(a)); end
    ps
end

# Проверяемое выражение почти всегда собрано строкой выше: `t = typeiii(lmm)`,
# `cib = confint(lmm)`, `Ws = _spW(r).W`. Поэтому к тексту утверждения
# добавляется ОДИН шаг назад по присваиваниям локальных имен внутри того же
# тестсета. Присваивание, которое строит или подгоняет модель, не следуется:
# модель - не та величина, которую сверяют.
function backstep(code, span, from, to; steps = 2)
    txt = join(code[span[1]:span[2]], "\n")
    seen = Set{Int}()
    for _ in 1:steps
        ids = unique(map(m -> m.match,
                         eachmatch(r"(?<![A-Za-z0-9_.])[A-Za-zθ_][A-Za-z0-9_θ]*", txt)))
        grow = String[]
        for v in ids
            re = Regex("^\\s*" * esc_re(v) * "\\s*(?:,\\s*\\w+\\s*)?=(?!=)")
            for i in from:(span[1] - 1)
                (i in seen || !occursin(re, code[i])) && continue
                occursin(r"LMM\(|fit!?\(", code[i]) && continue
                push!(seen, i); push!(grow, code[i])
            end
        end
        isempty(grow) && break
        txt *= "\n" * join(grow, "\n")
    end
    txt
end

struct Hit
    tag::String
    kind::Symbol
    testset::String
    sec::Int
    asserted::Bool
    external::Bool
    broken::Bool
    labels::Vector{String}
end

# какие эталоны названы в тексте утверждения
function reflabels(F, txt)
    out = String[]
    for (toks, label) in F.refs
        any(t -> occursin(plain(t), txt), toks) && label ∉ out && push!(out, label)
    end
    out
end

function scan(words; setre = nothing, pats = nothing)
    ps = pats === nothing ? vcat(map(patterns, words)...) : pats
    hits = Hit[]
    for F in FILES
        S = SRC[F.f]
        spans = assertspans(S.code)
        sets  = testsets(S.raw)
        deepest(i, pred) = (c = filter(t -> t.from <= i <= t.to && pred(t), sets);
                            isempty(c) ? nothing : c[argmax(map(t -> t.depth, c))])
        owner(i)   = (t = deepest(i, _ -> true); t === nothing ? "(вне тестсета)" : t.name)
        section(i) = (t = deepest(i, t -> secof(t.name) >= 0); t === nothing ? -1 : secof(t.name))
        if setre !== nothing
            for t in sets
                occursin(setre, t.name) || continue
                sp = filter(s -> t.from <= s[1] <= t.to, spans)
                isempty(sp) && continue
                txt = join(S.raw[t.from:t.to], "\n")
                ls  = reflabels(F, txt)
                push!(hits, Hit(F.tag, F.kind, t.name, secof(t.name), true,
                                !isempty(ls), any(x -> x[3], sp) && !isempty(ls), ls))
            end
        end
        seen = Set{Tuple{String,Int,Bool,Bool,Bool}}()
        for (a, b, brk) in spans
            t  = deepest(a, _ -> true)
            cs = backstep(S.code, (a, b), t === nothing ? 1 : t.from, t === nothing ? a : t.to)
            any(p -> occursin(p, cs), ps) || continue
            rs = join(S.raw[a:b], "\n")
            ls = reflabels(F, rs)
            k  = (owner(a), section(a), true, !isempty(ls), brk)
            k in seen && continue
            push!(seen, k)
            push!(hits, Hit(F.tag, F.kind, owner(a), section(a), true, !isempty(ls), brk, ls))
        end
        for (i, l) in enumerate(S.code)
            any(s -> s[1] <= i <= s[2], spans) && continue
            any(p -> occursin(p, l), ps) || continue
            k = (owner(i), section(i), false, false, false)
            k in seen && continue
            push!(seen, k)
            push!(hits, Hit(F.tag, F.kind, owner(i), section(i), false, false, false, String[]))
        end
    end
    hits
end

#-------------------------------------------------------------------------------
# ячейки таблиц
#-------------------------------------------------------------------------------

function ranges(ns)
    isempty(ns) && return ""
    out, i = String[], 1
    while i <= length(ns)
        j = i
        while j < length(ns) && ns[j+1] == ns[j] + 1; j += 1; end
        push!(out, j > i + 1 ? "$(ns[i])–$(ns[j])" : join(ns[i:j], ","))
        i = j + 1
    end
    join(out, ",")
end

secs(hs) = sort!(unique!([h.sec for h in hs if h.sec >= 0]))

# функциональная сторона: сколько тестсетов задействуют имя, звездочка - если
# ни в одном утверждении оно не стоит
function funccell(hits; mark = true)
    parts = String[]
    for F in FILES
        F.kind == :func || continue
        hf = filter(h -> h.tag == F.tag, hits)
        isempty(hf) && continue
        n  = length(unique(map(h -> h.testset, hf)))
        ha = filter(h -> h.asserted, hf)
        push!(parts, "`$(F.tag)`" * (n == 1 ? "" : "×$n") * (mark && isempty(ha) ? "\\*" : ""))
    end
    isempty(parts) ? "-" : join(parts, ", ")
end

# валидационная сторона: секции, где значение сверено с внешним эталоном;
# «!» - среди них есть зафиксированное расхождение; «*» - имя в прогоне есть,
# но с эталоном не сверяется
function valcell(hits; forced = Dict{String,Vector{Int}}(), bang = false, mark = true)
    parts = String[]
    for F in FILES
        F.kind == :val || continue
        hf = filter(h -> h.tag == F.tag, hits)
        fs = get(forced, F.tag, Int[])
        isempty(hf) && !haskey(forced, F.tag) && continue
        he = filter(h -> h.external, hf)
        sc = sort!(unique!(vcat(secs(he), fs)))
        if isempty(he) && !haskey(forced, F.tag)
            mark || continue
            push!(parts, "`$(F.tag)`\\*")
        else
            brk = bang || any(h -> h.broken && h.external, hf)
            push!(parts, "`$(F.tag)`" * (isempty(sc) ? "" : " §" * ranges(sc)) * (brk ? "!" : ""))
        end
    end
    isempty(parts) ? "-" : join(parts, ", ")
end

function reftext(hits; forced = Dict{String,Vector{String}}())
    out = String[]
    for h in hits, l in h.labels
        h.external && l ∉ out && push!(out, l)
    end
    for (_, ls) in forced, l in ls
        l ∉ out && push!(out, l)
    end
    isempty(out) ? "-" : join(out, ", ")
end

#-------------------------------------------------------------------------------
# секции валидационных файлов, в которых есть хотя бы одно внешнее сравнение,
# и модели, которые в них подгоняются
#-------------------------------------------------------------------------------

function extsections(F)
    S = SRC[F.f]
    sets, spans = testsets(S.raw), assertspans(S.code)
    out = Int[]
    for t in sets
        secof(t.name) >= 0 || continue
        for (a, b, _) in spans
            t.from <= a <= t.to || continue
            isempty(reflabels(F, join(S.raw[a:b], "\n"))) && continue
            push!(out, secof(t.name)); break
        end
    end
    sort!(unique!(out))
end

const EXTSEC = Dict(F.tag => extsections(F) for F in FILES if F.kind == :val)

# прогоны SPSSRun из validation_spss.jl
function runinfo()
    S = SRC["validation_spss.jl"]
    starts = [(i, match(r"^const (SP_\w+) = SPSSRun\(", l).captures[1])
              for (i, l) in enumerate(S.code) if occursin(r"^const SP_\w+ = SPSSRun\(", l)]
    sets, spans = testsets(S.raw), assertspans(S.code)
    runs = Any[]
    for (i, sym) in starts
        # блок = сам вызов SPSSRun(...), по балансу скобок: иначе в него
        # попадают вспомогательные определения, стоящие ниже
        j, b = i, balance(S.code[i])
        while b > 0 && j < length(S.code)
            j += 1; b += balance(S.code[j])
        end
        txt  = join(S.code[i:j], "\n")
        mn   = match(r"\"([^\"]+)\"", join(S.raw[i:j], "\n"))
        mr   = match(r"(?<![\w.])(\d+\.\d+)\s*,", txt)
        st   = [s for s in STRUCTS if occursin(word(s), txt)]
        # набор данных берется из подписи модели: в коде блока стоит имя
        # вспомогательной функции, а не набора
        nm   = mn === nothing ? "" : mn.captures[1]
        ds   = [d for d in DATASETS if occursin(word(d), nm)]
        dv   = [d for d in DATASETS if occursin(word(d), txt)]
        sc = Int[]
        for t in sets
            secof(t.name) >= 0 || continue
            any(s -> t.from <= s[1] <= t.to, spans) || continue
            body = join(S.code[t.from:t.to], "\n")
            (occursin(word(sym), body) || occursin("SP_RUNS", body)) || continue
            push!(sc, secof(t.name))
        end
        push!(runs, (sym = sym, broken = occursin("broken_wo = true", txt), name = nm,
                     data = isempty(dv) ? (isempty(ds) ? "" : first(ds)) : first(dv),
                     datavars = dv, structs = st,
                     reml = mr === nothing ? "-" : mr.captures[1],
                     secs = sort!(unique!(sc))))
    end
    runs
end

const RUNS = runinfo()

# секции валидационных файлов, где значение сверяется с эталоном НА МОДЕЛИ,
# использующей это имя: так считаются структуры и наборы данных, которые сами
# внутри утверждений не стоят
function modelsecs(n)
    out  = Dict{String,Vector{Int}}()
    labs = Dict{String,Vector{String}}()
    re   = word(n)
    for F in FILES
        F.kind == :val || continue
        S = SRC[F.f]
        sets, spans = testsets(S.raw), assertspans(S.code)
        # учитывается самый вложенный подходящий тестсет: внешний охватывает
        # несколько моделей, и его эталоны смешались бы
        match_ts(t) = (occursin(re, join(S.code[t.from:t.to], "\n")) || occursin(re, t.name)) &&
                      any(sp -> t.from <= sp[1] <= t.to, spans)
        sc, hit, ls = Int[], false, String[]
        for t in sets
            any(t2 -> t2.from > t.from && t2.to <= t.to && match_ts(t2), sets) && continue
            ll = String[]
            for sp in spans
                t.from <= sp[1] <= t.to || continue
                for l in reflabels(F, join(S.raw[sp[1]:sp[2]], "\n")); l in ll || push!(ll, l); end
            end
            isempty(ll) && continue
            (occursin(re, join(S.code[t.from:t.to], "\n")) || occursin(re, t.name)) || continue
            hit = true
            for l in ll; l in ls || push!(ls, l); end
            if secof(t.name) >= 0
                push!(sc, secof(t.name))
            else
                c = filter(x -> x.from <= t.from <= x.to && secof(x.name) >= 0, sets)
                isempty(c) || push!(sc, secof(c[argmax(map(x -> x.depth, c))].name))
            end
        end
        if F.tag == "val-spss"
            for r in RUNS
                (any(x -> occursin(re, x), r.structs) || n == r.data || n in r.datavars) || continue
                a = filter(s -> s in EXTSEC[F.tag], r.secs)
                isempty(a) && continue
                hit = true; append!(sc, a)
                for (_, l) in F.refs; l in ls || push!(ls, l); end
            end
        end
        hit || continue
        out[F.tag]  = sort!(unique!(sc))
        labs[F.tag] = ls
    end
    (secs = out, labels = labs)
end

#-------------------------------------------------------------------------------
# публичные имена
#-------------------------------------------------------------------------------

const PUBLIC = sort(filter(n -> n != "Metida", string.(names(Metida))))

const AREA = Dict{String,String}()
for (a, ns) in [
    "Model specification" => ["LMM", "VarEffect", "@covstr", "@lmmformula", "@formula", "RawCoding",
                              "CovarianceType", "MetidaModel", "AbstractCovarianceType",
                              "AbstractCovmatMethod"],
    "Covariance structure" => STRUCTS,
    "Fitting" => ["fit", "fit!", "hessian", "getlog"],
    "Objective function" => ["logreml", "m2logreml", "logml", "m2logml", "loglikelihood"],
    "Estimates" => ["coef", "coefnames", "coeftable", "theta", "thetalength", "stderror", "vcov", "confint"],
    "Model summary" => ["nobs", "dof", "dof_residual", "aic", "bic", "aicc", "caic", "isfitted",
                        "islinear", "modelmatrix", "response", "responsename", "crossmodelmatrix",
                        "rankx", "nblocks", "predict", "residuals"],
    "Matrices" => ["gmatrix", "rmatrix", "vmatrix", "vmatrix!", "raneff", "raneff_table", "g_shrinkage"],
    "Inference" => ["dof_satter", "dof_contain", "lcontrast", "typeiii", "contrast", "estimate", "lsmeans", "emmeans"],
    "Simulation" => ["rand", "rand!", "bootstrap"],
    "Multiple imputation" => ["MILMM", "milmm", "miboot"],
    "Spatial" => ["edistance"],
    ]
    for n in ns; AREA[n] = a; end
end
area(n) = get(AREA, n, "Other")

#-------------------------------------------------------------------------------
# таблицы
#-------------------------------------------------------------------------------

mdcell(s) = replace(string(s), "|" => "\\|")

function table(rows, header)
    println("| ", join(header, " | "), " |")
    println("|", join(fill("---", length(header)), "|"), "|")
    for r in rows; println("| ", join(mdcell.(r), " | "), " |"); end
end

function rawdump()
    for n in vcat(PUBLIC, STRUCTS)
        hs = scan([n])
        println("\n", n, "   [", area(n), "]")
        for h in hs
            println("    ", h.asserted ? (h.external ? "REF    " : "assert ") : "setup  ",
                    h.broken ? "broken " : "       ",
                    rpad(h.tag, 9), h.sec >= 0 ? rpad("§" * string(h.sec), 5) : "     ",
                    h.testset, isempty(h.labels) ? "" : "   <- " * join(h.labels, ", "))
        end
    end
end

function apitable()
    byarea = Dict{String,Vector{Any}}()
    for n in PUBLIC
        (haskey(ALIAS, n) || area(n) == "Covariance structure") && continue
        hs = scan([n])
        push!(get!(byarea, area(n), Any[]),
              ["`$n`", funccell(hs), valcell(hs), reftext(hs)])
    end
    for a in ["Model specification", "Fitting", "Objective function", "Estimates", "Model summary",
              "Matrices", "Inference", "Simulation", "Multiple imputation", "Spatial", "Other"]
        haskey(byarea, a) || continue
        println("\n### ", a, "\n")
        table(byarea[a], ["Name", "Functional", "Validation", "Reference"])
    end
end

docstr(n) = try string(eval(Meta.parse("@doc Metida." * n))) catch; "" end

function sides(s)
    d = docstr(s)
    m = match(r"Same as (\w+)", d)
    m === nothing || (d *= " " * docstr(m.captures[1]))
    occursin(r"only for repeated|subsequent repeated effect|R-part"i, d) ? "repeated" : "random, repeated"
end

runbroken(n) = any(r -> r.broken && any(x -> occursin(word(n), x), r.structs), RUNS)

function structtable()
    rows = Any[]
    for s in STRUCTS
        isdefined(Metida, Symbol(s)) || continue
        hs = scan([s]); ms = modelsecs(s)
        push!(rows, ["`$s`", sides(s), funccell(hs; mark = false),
                     valcell(hs; forced = ms.secs, bang = runbroken(s)),
                     reftext(hs; forced = ms.labels)])
    end
    table(rows, ["Structure", "Side", "Functional", "Validation", "Reference"])
end

function aliastable()
    rows = Any[]
    for (long, short) in sort(collect(ALIAS), by = last)
        isdefined(Metida, Symbol(long)) || continue
        push!(rows, ["`$long`", "`$short`", funccell(scan([long]))])
    end
    table(rows, ["Constructor", "Short name", "Functional"])
end

# опция ищется в форме именованного аргумента: `; k = v`, `, k = v`, либо с
# начала строки в многострочном вызове
kwpattern(k) = Regex("(?:^|[;,(])\\s*" * esc_re(k) * "\\s*=(?!=)", "m")

# имя вроде `n` встречается и как обычная переменная, поэтому для таких опций
# требуется вызов-владелец в той же строке
kwpattern(k, owners) = isempty(owners) ? kwpattern(k) :
    Regex("\\b(?:" * join(map(esc_re, owners), "|") * ")\\([^\\n]*\\b" *
          esc_re(k) * "\\s*=(?!=)")

const OPTIONROWS = vcat([(k, "`fit!`", String[]) for k in fitkeywords()], OTHEROPTIONS)

function optiontable()
    rows = Any[]
    for (k, where, owners) in OPTIONROWS
        hs = scan(String[]; pats = [kwpattern(k, owners)])
        push!(rows, ["`$k`", where, funccell(hs; mark = false), valcell(hs; mark = false)])
    end
    table(rows, ["Option", "Where", "Functional", "Validation"])
    bare = [k for (k, _, o) in OPTIONROWS if isempty(scan(String[]; pats = [kwpattern(k, o)]))]
    isempty(bare) || println("\nWith no coverage at all: `", join(bare, "`, `"), "`.")
end

function quantitytable()
    rows = Any[]
    for (q, ws, setre) in QUANTITIES
        hs = scan(ws; setre = setre)
        nm = isempty(ws) ? "-" : "`" * join(ws, "`, `") * "`"
        push!(rows, [q, nm, funccell(hs), valcell(hs), reftext(hs)])
    end
    table(rows, ["Quantity", "Names", "Functional", "Validation", "Reference"])
end

function runstable()
    rows = [["`" * r.sym * "`", r.name,
             isempty(r.data) ? "-" : "`" * r.data * "`",
             isempty(r.structs) ? "-" : "`" * join(r.structs, "`, `") * "`",
             r.reml, "§" * ranges(r.secs), r.broken ? "!" : ""] for r in RUNS]
    table(rows, ["Run", "SPSS model", "Dataset", "Structure", "SPSS −2logREML", "Checked in", "Open"])
end

function datasettable()
    rows = Any[]
    for d in DATASETS
        hs = scan([d]); ms = modelsecs(d)
        push!(rows, ["`$d`", funccell(hs; mark = false), valcell(hs; forced = ms.secs),
                     reftext(hs; forced = ms.labels)])
    end
    table(rows, ["Dataset", "Functional", "Validation", "Reference"])
end

# зафиксированные расхождения: каждое стоит под @test_broken
function brokentable()
    rows = Any[]
    for F in FILES
        F.kind == :val || continue
        S = SRC[F.f]
        sets, spans = testsets(S.raw), assertspans(S.code)
        for (a, b, brk) in spans
            brk || continue
            c = filter(t -> t.from <= a <= t.to && secof(t.name) >= 0, sets)
            sec = isempty(c) ? "-" : "§" * string(secof(c[argmax(map(t -> t.depth, c))].name))
            txt = strip(replace(join(S.raw[a:b], " "), r"\s+" => " "))
            txt = replace(txt, r"^@test_broken\s*" => "")
            push!(rows, ["`$(F.tag)`", sec, "`" * first(txt, 96) * "`"])
        end
    end
    table(rows, ["File", "Section", "Assertion held open"])
end

function notvalidated()
    ext(hs, ms = Dict{String,Vector{Int}}()) =
        any(h -> h.external, hs) || any(!isempty, values(ms))
    nv = [n for n in PUBLIC if !haskey(ALIAS, n) && area(n) != "Covariance structure" &&
          !ext(scan([n]))]
    st = [s for s in STRUCTS if isdefined(Metida, Symbol(s)) &&
          !ext(scan([s]), modelsecs(s).secs)]
    qt = [q for (q, ws, re) in QUANTITIES if !ext(scan(ws; setre = re))]
    (names = nv, structs = st, quantities = qt)
end

#-------------------------------------------------------------------------------
# страница
#-------------------------------------------------------------------------------

const LEGEND = """
# Traceability

For every public name, covariance structure and reported quantity: where it is
checked, and against what. The tables are generated from the test sources by
`docs/validation/traceability.jl`; the prose around them is written by hand.

Two kinds of check, and they answer different questions.

  * **Functional** - the API does what it says. The comparison is against
    Metida's own values and against analytically known results, so a passing
    functional test says nothing about agreement with other software.
  * **Validation** - the value is compared with an outside reference: IBM SPSS
    Statistics, MixedModels.jl computed in the same run, or a published table.

| Tag | File | Kind | Reference |
|---|---|---|---|
| `test` | `test/test.jl` | functional | Metida's own values |
| `acov` | `test/test_acov_band_block.jl` | functional | Metida's own values |
| `newstr` | `test/test_rtoe.jl` | functional | equivalences between structures |
| `regr` | `test/regressions.jl` | functional | fixed defects, guarded |
| `val-mm` | `docs/validation/validation_mm.jl` | validation | MixedModels.jl (same run), IBM SPSS |
| `val-be` | `docs/validation/validation_be.jl` | validation | IBM SPSS, and Schütz et al. 2020 for the intervals |
| `val-spss` | `docs/validation/validation_spss.jl` | validation | IBM SPSS, covariance-parameter inference |

All three validation categories run from `docs/validation/validation.jl` and
from the report driver, independently of the functional `Pkg.test()` suite.

Reading a cell:

  * `test`×22 - 22 testsets of `test.jl` exercise the name.
  * `val-mm` §1,5,7 - in sections 1, 5 and 7 of that file the value is
    compared with the outside reference. Section numbers are the numbered
    testsets, which the files print as they run.
  * `val-spss` §4! - among those comparisons is one held open as a recorded
    disagreement. The "Recorded disagreements" table below lists them.
  * `val-be` with no section - validated there, but that file's testsets carry
    no numbers, so there is nothing to point at more precisely than the file.
  * `val-spss`\\* - the file exercises the name, but nothing there compares its
    value with the reference. Preconditions (`isfitted`), structural checks
    (term names, the shape of a contrast matrix) and setup are of this kind.
  * `test`\\* - in a functional column the star means the name occurs only in
    setup, never inside an assertion of that file.
  * `-` - not present in files of that kind.

A comparison counts as external only if the assertion carries the reference:
a tolerance constant (`SPSS_ATOL`, `SPSS_PRINT`), a field of the reference
record (`r.reml`, `r.est`, `r.se`), a reference vector (`REMLS_REF_B`,
`REMLS_REF_C`, `PUBLISHED_LCI`, `PUBLISHED_UCI`), or
the marker `# ref SPSS` where the reference stands as a literal. For structures and
datasets the rule is different, because they never appear inside an assertion:
the section counts if a model built with that structure, or on that dataset, is
the one being compared.

For the exact testsets behind any cell:

```
julia --project=docs docs/validation/traceability.jl --raw
```

By default the page is written to `docs/validation/output/traceability.md`
(`OUTDIR` from `paths.jl`). Regenerate the Documenter page after changing the
test layout (overwrites `docs/src/traceability.md`, so it is never the default):

```
julia --project=docs docs/validation/traceability.jl --write
```
"""

const NOTES = """
### What that list means

Some of it is covered through an equivalence, some of it is an open item.

  * `logreml` and `loglikelihood` are fixed transforms of `-2logREML`, and
    `test.jl` asserts the relations on the same fit, so the validated quantity
    is the objective function itself. `logml` and `m2logml` are a different
    objective: ML, not REML, and no outside reference is quoted for it.
  * `aic`, `bic`, `aicc`, `caic` are functions of `-2logREML` and the parameter
    count. `test.jl` pins fixed values for all four and asserts the relation
    itself for `aic` (`aic == -2logREML + 2 * thetalength`).
  * `TOEPP(p)` and `TOEPHP(p)` at full order equal `TOEP` and `TOEPH`, which
    `test_rtoe.jl` asserts and `validation_spss.jl` validates against
    SPSS. For `p` below the full order there is no outside reference.
  * `gmatrix`, `rmatrix`, `vmatrix!` are the parts V is built from and `raneff`
    is computed from V. They are validated only through what V produces: the
    objective function, the estimates and their standard errors.
  * `ACOV`, `BAND`, `SWC` and the spatial structures have no outside reference
    quoted. This is an open item, listed in
    [`devdocs/VALIDATION-REGISTRY.md`](https://github.com/PharmCat/Metida.jl/blob/master/devdocs/VALIDATION-REGISTRY.md)
    section 1.5.
  * `dof_contain` has no outside reference. Containment degrees of freedom are
    defined by the rule the software implements, so a reference value would
    have to come with the rule it was computed under.
  * `lcontrast` builds the estimable functions. Its matrices are asserted
    against what the Type III rule prescribes (Goodnight 1980) - an analytic
    reference rather than another program's output - and the `F` and degrees of
    freedom they produce are compared with SPSS in `val-spss` §4. `contrast`
    takes an `L` the user supplies, so it has no matrix of its own to compare.
  * `lsmeans` and `emmeans` build `L` for least-squares means and are compared
    with SPSS output in `val-spss` §8: the main-effects means, the interaction
    cells, the factor-by-covariate case and the missing-data cells, plus the
    `at` (covariate value) and `pairwise` options. `§8` in the tables points at
    that section of `validation_spss.jl`; the SPSS side lives in
    `spss/lsmeans_run.sps`, and the Metida numbers behind it in
    `references/lsmeans_probe.csv` (regenerated by `lsmeans_probe.jl`).
  * Constructors, front ends and predicates - `LMM`, `VarEffect`, `@covstr`,
    `fit!`, `isfitted`, `coefnames` - are not quantities. They are exercised in
    every validated model, and a wrong result in any of them would move the
    values that are compared. `@lmmformula` and `coeftable` appear in no
    validation file at all: they are covered by the functional suite only.
  * `bootstrap`, `rand`, `rand!` and multiple imputation are simulation
    machinery: they are checked for internal consistency and for reproducibility
    under a fixed seed, which is what can be asserted about them.
"""

function page()
    println(LEGEND)
    println("\n## Public API\n")
    println("Exported names, by area. Non-exported names that the tests use")
    println("(`milmm`, `miboot`, `MILMM`) appear in the Quantities table instead.\n")
    apitable()
    println("\n## Covariance structures\n")
    println("Side: where the structure may be used, from its own docstring - not from")
    println("the tests. A section number here means a model built with that structure")
    println("was compared with the reference in that section.\n")
    structtable()
    println("\n### Constructor aliases\n")
    println("Long constructor names and their short aliases. The functional tests assert")
    println("that both forms produce the same type; validation uses the short form.\n")
    aliastable()
    println("\n## Options\n")
    println("Keyword arguments, and where they are exercised. The `fit!` list is read")
    println("from `src/fit.jl`, so a new keyword cannot go missing from this table. An")
    println("option is not a value, so there is nothing of its own to compare and the")
    println("star is left off: a section number here means the option name stands in")
    println("the compared call itself, and a blank means it does not - the option may")
    println("still have been set on the model that section compares.\n")
    optiontable()
    println("""
`solver` needs MetidaNLopt.jl or MetidaCu.jl, which are separate packages and
not in this test environment. The rest of the uncovered list are optimizer
controls: nothing asserts what changing a tolerance or an iteration limit does
to the result.
""")
    println("\n## Quantities\n")
    println("What is compared, rather than which function is called. `_spW` is a helper")
    println("in `validation_spss.jl`, not public API. A row that groups several names is")
    println("marked from the strongest of them; the Public API table above says which of")
    println("them carries the comparison.\n")
    quantitytable()
    println("\n## SPSS runs, category 3\n")
    println("The eight models behind sections 0-4 of `validation_spss.jl`. Sections 5")
    println("and 6 build their own models: the ρ = 1 boundary and a rank-deficient fit.")
    println("Section 7 checks the Kenward-Roger implementation and keeps unresolved SPSS parity cases visible.")
    println("`!` marks a run that carries a recorded disagreement.\n")
    runstable()
    println("\n## Recorded disagreements\n")
    println("Every assertion in the validation files that is held open with")
    println("`@test_broken` rather than hidden behind a loose tolerance. A `!` above")
    println("points at comparisons that disagree with a reference. Kenward-Roger")
    println("is implemented; the s10_linc F statistics and boundary DF of 14 are")
    println("documented expected mismatches. Boundary Satterthwaite follows a")
    println("simulation-verified NaN policy rather than reproducing SPSS 13.24997.")
    println("Only assertions listed below remain open.\n")
    brokentable()
    println("\n## Datasets\n")
    println("`dfrds` is a local name used by two files for different data: ")
    println("`csv/berds2x2/rds1.csv` in `test.jl`, `csv/berds/rds1`…`rds30.csv` in")
    println("`validation_be.jl`.\n")
    datasettable()
    nv = notvalidated()
    println("\n## Not compared with an external reference\n")
    println("Complement of the tables above, derived the same way: nothing in a")
    println("validation file compares these with an outside value.\n")
    println("**Names.** ", isempty(nv.names) ? "none" : "`" * join(nv.names, "`, `") * "`", "\n")
    println("**Structures.** ", isempty(nv.structs) ? "none" : "`" * join(nv.structs, "`, `") * "`", "\n")
    println("**Quantities.** ", isempty(nv.quantities) ? "none" : join(nv.quantities, "; "), "\n")
    println(NOTES)
end

# redirect_stdout принимает поток, но не IOBuffer, поэтому через временный файл
pagestring() = mktemp() do p, io
    redirect_stdout(page, io)
    flush(io)
    read(p, String)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "--raw" in ARGS
        rawdump()
    elseif "--write" in ARGS
        # Documenter-страница: только по явному флагу, перезаписывает docs/src
        dst = joinpath(ValidationPaths.DOCS_ROOT, "src", "traceability.md")
        write(dst, pagestring())
        println(stderr, "written: ", abspath(dst))
    elseif "--print" in ARGS
        print(pagestring())
    else
        # умолчание: страница в OUTDIR, ничего в репозитории не перезаписывается
        dst = ValidationPaths.outpath("traceability.md")
        mkpath(dirname(dst))
        write(dst, pagestring())
        println(stderr, "written: ", abspath(dst))
    end
end

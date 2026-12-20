################################################################################
# Сборка словаря эталонов: разбирает тестовый файл, находит все модели и все
# утверждения, которые сравнивают результат с ЗАПИСАННЫМ В КОД числом, и
# выносит эти числа в CSV. Дальше тесты читают их через `ref("ключ")`
# (test/references.jl), а не хранят у себя.
#
#   julia --project=docs docs/validation/make_references.jl
#       # отчет на stdout, ничего не записывается (dry-run по умолчанию)
#   julia --project=docs docs/validation/make_references.jl --write
#       # CSV в test/references/ + перезапись test/test.jl
#
# Три файла в test/references/ (REFDIR из paths.jl):
#   models.csv   одна строка на модель: где объявлена, набор данных, формула,
#                назначение; из нее же собирается синтаксис SPSS
#   effects.csv  по строке на случайный и повторный эффект модели: сторона,
#                выражение эффекта, субъект, структура ковариации
#   values.csv   по строке на (модель, величина, вариант, индекс): значение,
#                допуск, источник эталона
#
# Инструмент одноразовый по смыслу: после переписывания test.jl числа живут
# только в CSV, и повторный разбор их в коде уже не найдет. Запускать его
# снова нужно, когда в тесты добавлены новые модели или новые числа.
################################################################################

if !isdefined(@__MODULE__, :ValidationPaths)
    include(joinpath(@__DIR__, "paths.jl"))
end
using .ValidationPaths

# исходники читаются из test/, CSV пишутся в test/references/: без явного
# --write скрипт только печатает отчет и ничего не записывает
const R = ValidationPaths.TEST_ROOT
const FILES = ["test.jl"]

#-------------------------------------------------------------------------------
# подготовка исходника
#-------------------------------------------------------------------------------

function prep(file)
    raw  = readlines(joinpath(R, file))
    code = similar(raw)
    inblock = false; instr = false
    for (i, l) in enumerate(raw)
        s = l
        if inblock
            j = findfirst("=#", s)
            j === nothing && (code[i] = ""; continue)
            s = " "^last(j) * s[last(j)+1:end]; inblock = false
        end
        while (j = findfirst("#=", s)) !== nothing
            k = findnext("=#", s, last(j))
            if k === nothing; s = s[1:first(j)-1]; inblock = true; break; end
            s = s[1:first(j)-1] * " " * s[last(k)+1:end]
        end
        if instr
            j = findfirst('"', s)
            j === nothing && (code[i] = ""; continue)
            s = " "^j * s[nextind(s, j):end]; instr = false
        end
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
        instr = q; code[i] = String(take!(out))
    end
    (raw = raw, code = code)
end

balance(s) = count(c -> c in "([", s) - count(c -> c in ")]", s)

function testsets(lines)
    out, stack, depth = Any[], Any[], 0
    ind(l) = something(findfirst(!isequal(' '), l), 1) - 1
    for (i, l) in enumerate(lines)
        m = match(r"@testset\s+\"([^\"]*)\"", l)
        if m !== nothing
            push!(stack, (name = strip(m.captures[1]), from = i, depth = depth)); depth += 1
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

callrange(code, i, col = 1) = begin
    b = balance(code[i][col:end]); j = i
    while b > 0 && j < length(code); j += 1; b += balance(code[j]); end
    (i, j)
end

#-------------------------------------------------------------------------------
# короткие имена для тестсетов: они становятся префиксом ключа
#-------------------------------------------------------------------------------

const TSNAME = Dict(
    "Publick API basic tests"                        => "api",
    "Show functions"                                 => "show",
    "Errors test"                                    => "errors",
    "Random"                                         => "rand",
    "Sweep operator test"                            => "sweep",
    "Structures: spatial"                            => "spatial",
    "Missing data: bootstrap and multiple imputation" => "missing",
    "Structures: SWC (weighted covariance)"          => "swc",
    "API: constructor aliases and type hierarchy"    => "aliases",
    "Modifiers: ACOV / BAND / rho boundary"          => "modifiers",
    "Structures: TOEP / TOEPH repeated, BAND bases"  => "toepband",
)

const STOP = Set(["model", "predictor", "test", "and", "the", "with", "equiv",
                  "euqiv", "subjects", "terms", "type", "data"])

function slug(name)
    haskey(TSNAME, name) && return TSNAME[name]
    m = match(r"^\s*(\d+)\s*\.", name)
    m !== nothing && return "s" * m.captures[1]
    pre = startswith(strip(name), "Model:") ? "m" : ""
    body = replace(strip(name), r"^Model:\s*" => "")
    # пара структур вида CSH/SI уходит в конец ключа
    sm = match(r"\b([A-Z0-9]+(?:,\s*[A-Z0-9]+)*)\s*/\s*([A-Z0-9]+(?:\(\d\))?)", body)
    tail = ""
    if sm !== nothing
        tail = lowercase(replace(sm.match, r"[^A-Za-z0-9]+" => "_"))
        body = replace(body, sm.match => " ")
    end
    toks = [t for t in split(lowercase(replace(body, r"[^A-Za-z0-9]+" => " ")))
            if !isempty(t) && t ∉ STOP]
    parts = filter(!isempty, [pre, join(first(toks, 2), "_"), strip(tail, '_')])
    s = strip(replace(join(parts, "_"), r"_+" => "_"), '_')
    isempty(s) ? "x" : s
end

vslug(v) = isempty(v) ? "" :
    strip(replace(lowercase(replace(v, r"[^A-Za-z0-9=:_]" => " ")), r"[ =:]+" => "_"), '_')

#-------------------------------------------------------------------------------
# разбор одного файла
#-------------------------------------------------------------------------------

# `fit(Metida.LMM, @lmmformula(...), df)` - такая же модель, как `LMM(...)`,
# поэтому после `LMM` допускается и запятая, иначе модели, построенные через
# `fit(LMM, ...)`, не попадают в models.csv.
const LMMCALL = r"\b(?:Metida\.)?(?:fit\(\s*(?:Metida\.)?LMM\s*[,(]|LMM\()"
const DATASETS = ["df0m", "df0", "df1", "ftdf3", "ftdf2", "ftdf", "spatdf", "devday",
                  "dfrdsfda", "rep_missing", "dfrds", "hdp", "chdf"]
const STRUCTS = ["SI", "DIAG", "CS", "CSH", "AR", "ARH", "ARMA", "TOEPHP", "TOEPH",
                 "TOEPP", "TOEP", "UN", "ACOV", "BAND", "SWC", "SPEXPD", "SPEXP",
                 "SPPOWD", "SPPOW", "SPGAUD", "SPGAU", "CustomCovarianceStructure",
                 "CustomCovarianceType"]

# литерал эталона: число, вектор чисел, но не строка и не кортеж-размерность
const ACCESSORS = ["m2logreml", "logreml", "m2logml", "logml", "loglikelihood",
                   "coef", "coefn", "coefnames", "coeftable", "stderror", "vcov",
                   "theta", "thetalength", "dof", "dof_residual", "dof_satter",
                   "dof_contain", "aic", "bic", "aicc", "caic", "nobs", "rankx",
                   "fixedeffn", "nblocks", "raneffn", "gmatrix", "rmatrix", "vmatrix",
                   "raneff", "confint", "typeiii", "estimate", "contrast", "lcontrast",
                   "fvalue", "bootstrap", "reml_hessian", "reml_sweep_β", "msgnum"]

const LITRE = r"(≈|==)\s*(\[[^\];\"]*?\]|-?\d+\.?\d*(?:[eE][-+]?\d+)?)(\s*(?:atol\s*=\s*\S+)?\s*(?:rtol\s*=\s*\S+)?\s*)$"m

function scanfile(file)
    S = prep(file)
    sets = testsets(S.raw)
    tsrec(i) = (c = filter(t -> t.from <= i <= t.to, sets);
                isempty(c) ? nothing : c[argmax(map(t -> t.depth, c))])
    deepest(i) = (t = tsrec(i); t === nothing ? "(file)" : t.name)
    # путь тестсета от внешнего к внутреннему: по нему удобно выбирать эталоны
    tspath(i) = (c = sort(filter(t -> t.from <= i <= t.to, sets), by = t -> t.depth);
                 isempty(c) ? "(file)" : join([strip(t.name) for t in c], " / "))
    # slug тестсета; если в имени нет латиницы, берется родитель и номер внутри него
    function tslug(i)
        t = tsrec(i)
        t === nothing && return "file"
        s = slug(t.name)
        s == "x" || return s
        p = filter(x -> x.from < t.from && t.to <= x.to, sets)
        isempty(p) && return "x"
        par = p[argmax(map(x -> x.depth, p))]
        kids = sort(filter(x -> x.from > par.from && x.to <= par.to &&
                                x.depth == par.depth + 1, sets), by = x -> x.from)
        k = something(findfirst(x -> x.from == t.from, kids), 0)
        slug(par.name) * "_sub" * string(k)
    end

    models, refs, consts = Any[], Any[], Any[]
    covstrs  = Dict{String,String}()
    formulas = Dict{String,String}()
    lastmodel = ""
    byid    = Dict{String,Any}()
    factory = Dict{String,String}()
    env     = Dict{String,String}()
    dacc    = Dict{String,String}()   # переменная -> функция, которая ее дала
    variant = Dict{String,String}()
    seen    = Dict{String,Int}()
    newid(b) = (n = get(seen, b, 0) + 1; seen[b] = n; n == 1 ? b : b * "_" * string(n))
    dacc["__none__"] = "expr"

    i = 1
    while i <= length(S.code)
        l = S.code[i]

        # вариант подгонки: опции fit! запоминаются за переменной
        for m in eachmatch(r"\bfit!\(\s*(\w+)\s*;([^)]*)\)", l)
            v = m.captures[1]
            o = strip(replace(m.captures[2], r"\b(?:io|verbose|maxthreads)\s*=\s*[^,]+,?" => ""))
            variant[v] = strip(o, [' ', ',', ';'])
        end
        occursin(r"\bfit!\(\s*\w+\s*\)", l) &&
            (m = match(r"\bfit!\(\s*(\w+)\s*\)", l); variant[m.captures[1]] = "")

        # объект формулы, созданный заранее: lmmf = Metida.@lmmformula(...)
        mfo = match(r"^\s*(\w+)\s*=\s*(?:Metida\.)?@l?mmformula\(", l)
        if mfo !== nothing
            a2, b2 = callrange(S.code, i, 1)
            t2 = join(S.code[a2:b2], " ")
            fm = match(r"@l?mmformula\(", t2)
            formulas[mfo.captures[1]] = strip(first(splitargs(balancedarg(t2, fm.offset + length(fm.match) - 1)), 1)[1])
            i = b2 + 1; continue
        end

        # @covstr, сохраненный в переменную: VarEffect(subjspec, ...)
        mcs = match(r"^\s*(\w+)\s*=\s*(?:Metida\.)?@covstr\(", l)
        if mcs !== nothing
            a2, b2 = callrange(S.code, i, 1)
            t2 = join(S.code[a2:b2], " ")
            cs = match(r"@covstr\(", t2)
            covstrs[mcs.captures[1]] = strip(balancedarg(t2, cs.offset + length(cs.match) - 1))
            i = b2 + 1; continue
        end

        if occursin(LMMCALL, l)
            a, b = callrange(S.code, i, something(findfirst(LMMCALL, l)).start)
            txt  = join(S.code[a:b], "\n")
            # `S.code` - исходник с выбеленными строковыми литералами: по нему
            # ищут токены. Человекочитаемый вызов берется из `S.raw`, иначе
            # `wts = "wts"` превращается в `wts = " "`, а генератор SPSS теряет
            # имя столбца весов.
            rawtxt = join(S.raw[a:b], "\n")
            mv   = match(r"^\s*(\w+)\s*(\(\))?\s*=", l)
            var  = mv === nothing ? "" : mv.captures[1]
            isfac = mv !== nothing && mv.captures[2] !== nothing
            ts   = strip(deepest(a))
            id   = newid(tslug(a) * "_" * (isempty(var) ? "anon" : var))
            rec  = (id = id, var = var, from = a, to = b, testset = ts,
                    path = tspath(a), text = rawtxt,
                    data = (d = [x for x in DATASETS if occursin(Regex("(?<![A-Za-z0-9_.])" * x * "(?![A-Za-z0-9_])"), txt)];
                            isempty(d) ? "" : first(d)))
            push!(models, rec); byid[id] = rec
            isempty(var) || (isfac ? (factory[var] = id) : (env[var] = id; variant[var] = ""))
            lastmodel = id
            i = b + 1; continue
        end

        mf = match(r"^\s*(\w+)\s*=\s*(\w+)\(\)", l)
        if mf !== nothing && haskey(factory, mf.captures[2])
            env[mf.captures[1]] = factory[mf.captures[2]]
            variant[mf.captures[1]] = ""
            i += 1; continue
        end

        # именованная эталонная константа: вся правая часть - число или вектор
        mc = match(r"^(\s*)([A-Za-z]\w*)(\s*=\s*)(\[[^\];\"]*,[^\];\"]*\]|-?\d+\.\d+(?:[eE][-+]?\d+)?)\s*$", l)
        if mc !== nothing && !isempty(lastmodel) &&
           any(j -> occursin(Regex("(≈|==)\\s*" * mc.captures[2] * "(?![A-Za-z0-9_])"), S.code[j]),
               i+1:length(S.code))
            push!(consts, (line = i, to = i, name = mc.captures[2],
                           model = lastmodel, var = mc.captures[2],
                           acc = lowercase(replace(mc.captures[2], r"\d+$" => "")),
                           op = "=", lit = mc.captures[4], litfull = mc.captures[4],
                           tail = "", atol = "", rtol = "", variant = "",
                           testset = strip(deepest(i)), path = tspath(i), text = strip(l)))
            i += 1; continue
        end

        if occursin(r"@test(?![a-z_])", l)
            a, b = callrange(S.code, i, 1)
            rawtxt = join(S.raw[a:b], "\n")
            code1  = replace(join(S.code[a:b], " "), r"\s+" => " ")
            m = match(LITRE, rawtxt)
            if m !== nothing && !occursin("@test_throws", code1)
                left = code1[1:min(end, something(findfirst(r"(≈|==)", code1)).start)]
                mv = [v for v in keys(env)
                      if occursin(Regex("(?<![A-Za-z0-9_.])" * v * "(?![A-Za-z0-9_])"), left)]
                if !isempty(mv)
                    v    = argmax(length, mv)
                    accm = match(r"(?<![A-Za-z0-9_.])(?:Metida\.)?(\w+)\(", left)
                    acc  = accm === nothing ? "" : accm.captures[1]
                    acc in ("length", "size", "rank") && (i = b + 1; continue)
                    if acc in ("sum", "collect", "mean", "isapprox", "")
                        inner = accm === nothing ? left :
                                left[accm.offset+length(accm.match):end]
                        im = match(r"(?<![A-Za-z0-9_.])(?:Metida\.)?(\w+)\(", inner)
                        base = if im !== nothing
                            im.captures[1]
                        else
                            # локальная переменная и, если есть, читаемое поле
                            vm = match(Regex("(?<![A-Za-z0-9_.])(" * join(sort(collect(keys(dacc)), by = length, rev = true), "|") * ")(?:\\.(\\w+))?"), inner)
                            vm === nothing ? "expr" :
                                get(dacc, vm.captures[1], vm.captures[1]) *
                                (vm.captures[2] === nothing ? "" : "_" * vm.captures[2])
                        end
                        acc = isempty(acc) ? base : acc * "_" * base
                    end
                    push!(refs, (line = a, to = b, testset = strip(deepest(a)), var = v,
                                 model = env[v], acc = acc, op = m.captures[1],
                                 lit = m.captures[2], litfull = m.match,
                                 tail = m.captures[3],
                                 atol = (x = match(r"atol\s*=\s*(\S+)", code1); x === nothing ? "" : x.captures[1]),
                                 rtol = (x = match(r"rtol\s*=\s*(\S+)", code1); x === nothing ? "" : x.captures[1]),
                                 variant = get(variant, v, ""), path = tspath(a),
                                 text = strip(code1)))
                end
            end
            i = b + 1; continue
        end

        md = match(r"^\s*(\w+)\s*(?:,\s*(\w+)\s*)?=(?!=)(.*)$", l)
        if md !== nothing
            rhs = md.captures[3]
            src = [v for v in keys(env)
                   if occursin(Regex("(?<![A-Za-z0-9_.])" * v * "(?![A-Za-z0-9_])"), rhs)]
            if !isempty(src)
                m0 = env[argmax(length, src)]
                env[md.captures[1]] = m0
                variant[md.captures[1]] = get(variant, argmax(length, src), "")
                md.captures[2] === nothing || (env[md.captures[2]] = m0)
                am = match(Regex("(?<![A-Za-z0-9_.])(?:Metida\\.)?(" *
                                 join(ACCESSORS, "|") * ")\\("), rhs)
                am === nothing || (dacc[md.captures[1]] = am.captures[1];
                                   md.captures[2] === nothing ||
                                       (dacc[md.captures[2]] = am.captures[1]))
            end
        end
        i += 1
    end
    (file = file, models = models, refs = refs, consts = consts,
     covstrs = covstrs, formulas = formulas, raw = S.raw)
end

#-------------------------------------------------------------------------------
# спецификация модели: эффекты и назначение
#-------------------------------------------------------------------------------

# ---- аргументы вызова с учетом вложенности скобок ----
function balancedarg(txt, open_at)
    i = open_at; b = 0; j = i
    while j <= lastindex(txt)
        c = txt[j]
        c in "([" && (b += 1)
        c in ")]" && (b -= 1; b == 0 && break)
        j = nextind(txt, j)
    end
    txt[nextind(txt, i):prevind(txt, j)]
end

function splitargs(args)
    out, b, last = String[], 0, firstindex(args)
    for i in eachindex(args)
        c = args[i]
        c in "([" && (b += 1)
        c in ")]" && (b -= 1)
        if (c == ',' || c == ';') && b == 0
            push!(out, strip(args[last:prevind(args, i)])); last = nextind(args, i)
        end
    end
    push!(out, strip(args[last:end]))
    filter(!isempty, out)
end

# спецификация эффекта: `формула | субъект` и структура ковариации
function oneeffect(side, spec, strtxt, covstrs)
    spec = strip(spec)
    cs = match(r"@covstr\(", spec)
    if cs !== nothing
        spec = strip(balancedarg(spec, cs.offset + length(cs.match) - 1))
    elseif haskey(covstrs, spec)
        spec = covstrs[spec]
    end
    eff, subj = occursin("|", spec) ? strip.(split(spec, "|", limit = 2)) : (spec, "")
    st = [x for x in STRUCTS
          if occursin(Regex("(?<![A-Za-z0-9_.])(?:Metida\\.)?" * x * "(?![A-Za-z0-9_])"), strtxt)]
    (side = side, effect = String(eff), subject = String(subj),
     structure = isempty(st) ? "SI" : first(st))
end

function effects(m, covstrs = Dict{String,String}())
    out = Any[]
    txt = m.text
    # @lmmformula: клаузы random =/repeated = вида  eff | subj : STRUCT
    if occursin("@lmmformula", txt)
        for (side, key) in (("G", "random"), ("R", "repeated"))
            for mm in eachmatch(Regex("\\b" * key * "\\s*=\\s*([^,)]*)"), txt)
                spec = strip(mm.captures[1])
                st   = ""
                if occursin(":", spec)
                    parts = split(spec, ":", limit = 2)
                    spec, st = strip(parts[1]), strip(parts[2])
                end
                push!(out, oneeffect(side, spec, st, covstrs))
            end
        end
        return out
    end
    for (side, key) in (("G", "random"), ("R", "repeated"))
        p = findfirst(Regex("\\b" * key * "\\s*="), txt)
        p === nothing && continue
        tail = txt[first(p):end]
        q = findfirst(Regex("\\b" * (key == "random" ? "repeated" : "random") * "\\s*="), tail)
        q === nothing || (tail = tail[1:prevind(tail, first(q))])
        found = false
        for v in eachmatch(r"VarEffect\(", tail)
            args = splitargs(balancedarg(tail, v.offset + length(v.match) - 1))
            isempty(args) && continue
            push!(out, oneeffect(side, args[1], length(args) > 1 ? join(args[2:end], " ") : "", covstrs))
            found = true
        end
        # эффект задан переменной или другим выражением
        found || push!(out, oneeffect(side, strip(replace(tail, Regex("\\b" * key * "\\s*=") => "")),
                                      tail, covstrs))
    end
    out
end

const VALUESCSV = joinpath(ValidationPaths.REFDIR, "values.csv")

# model_id, у которых значения уже записаны: инструмент можно запускать снова,
# и он не должен понижать их до «other» и не должен терять строки
# разбор строки CSV с учетом кавычек
function csvsplit(l)
    out, cur, q = String[], IOBuffer(), false
    i = firstindex(l)
    while i <= lastindex(l)
        c = l[i]
        if c == '"'
            if q && i < lastindex(l) && l[nextind(l, i)] == '"'
                print(cur, '"'); i = nextind(l, i)
            else
                q = !q
            end
        elseif c == ',' && !q
            push!(out, String(take!(cur)))
        else
            print(cur, c)
        end
        i = nextind(l, i)
    end
    push!(out, String(take!(cur)))
    out
end

# Прежние строки читаются по ИМЕНАМ полей: схему можно расширять, старые
# строки при этом сохраняются и недостающие колонки добираются по модели.
function existingvalues()
    isfile(VALUESCSV) ||
        return (keys = Set{String}(), models = Set{String}(), rows = Dict{String,String}[])
    ls = readlines(VALUESCSV)
    length(ls) < 2 &&
        return (keys = Set{String}(), models = Set{String}(), rows = Dict{String,String}[])
    hdr = csvsplit(ls[1])
    rows, ks, ms = Dict{String,String}[], Set{String}(), Set{String}()
    for l in ls[2:end]
        f = csvsplit(l); length(f) < 2 && continue
        d = Dict{String,String}(hdr[i] => (i <= length(f) ? f[i] : "") for i in eachindex(hdr))
        push!(rows, d); push!(ks, d["key"]); push!(ms, d["model_id"])
    end
    (keys = ks, models = ms, rows = rows)
end

const OLD = existingvalues()

# формула модели: из @formula/@lmmformula в самом вызове либо из объекта
# формулы, созданного раньше и переданного первым аргументом
function formulaof(m, formulas)
    for re in (r"@formula\(", r"@lmmformula\(")
        mm = match(re, m.text)
        mm === nothing && continue
        arg = balancedarg(m.text, mm.offset + length(mm.match) - 1)
        return strip(first(splitargs(arg), 1)[1])
    end
    mv = match(r"LMM\(\s*(\w+)\s*,", m.text)
    mv !== nothing && haskey(formulas, mv.captures[1]) && return formulas[mv.captures[1]]
    ""
end

purpose(m, refs) = occursin("Errors test", m.testset) ? "error" :
                   occursin("Show functions", m.testset) ? "show" :
                   (any(r -> r.model == m.id, refs) || m.id in OLD.models) ? "reference" : "other"

#-------------------------------------------------------------------------------
# ключи и значения
#-------------------------------------------------------------------------------

# значение хранится текстом ровно как в исходнике: целое остается целым
parsevec(lit) = startswith(strip(lit), "[") ?
    [strip(x) for x in split(strip(strip(lit), ['[', ']']), ",") if !isempty(strip(x))] :
    [strip(lit)]

function keyed(refs)
    out, used = Any[], Dict{String,Int}()
    for r in refs
        base = r.model * "." * r.acc
        isempty(r.variant) || (base *= "." * vslug(r.variant))
        n = get(used, base, 0) + 1
        used[base] = n
        key = n == 1 ? base : base * "." * string(n)
        push!(out, (ref = r, key = key, values = parsevec(r.lit)))
    end
    out
end

#-------------------------------------------------------------------------------
# запись
#-------------------------------------------------------------------------------

csvq(s) = occursin(r"[\",\n]", string(s)) ? "\"" * replace(string(s), "\"" => "\"\"") * "\"" : string(s)
csvrow(io, xs) = println(io, join(csvq.(xs), ","))

function writeall(scans)
    dir = ValidationPaths.REFDIR; mkpath(dir)
    open(joinpath(dir, "models.csv"), "w") do io
        csvrow(io, ["model_id", "file", "line", "testset", "testset_path", "variable",
                    "dataset", "purpose", "formula", "call"])
        for s in scans, m in s.models
            csvrow(io, [m.id, s.file, m.from, m.testset, m.path, m.var, m.data,
                        purpose(m, s.refs), formulaof(m, s.formulas),
                        replace(m.text, r"\s+" => " ")])
        end
    end
    open(joinpath(dir, "effects.csv"), "w") do io
        csvrow(io, ["model_id", "side", "effect", "subject", "structure"])
        for s in scans, m in s.models, e in effects(m, s.covstrs)
            csvrow(io, [m.id, e.side, e.effect, e.subject, e.structure])
        end
    end
    hdr = ["key", "model_id", "testset", "quantity", "variant", "index", "value",
           "atol", "rtol", "source", "file", "line", "description"]
    # путь тестсета по номеру строки: именно там стоит утверждение
    setsof = Dict(s.file => testsets(prep(joinpath(R, s.file)).raw) for s in scans)
    function pathat(file, line)
        haskey(setsof, file) || return ""
        n = tryparse(Int, string(line)); n === nothing && return ""
        c = sort(filter(t -> t.from <= n <= t.to, setsof[file]), by = t -> t.depth)
        isempty(c) ? "" : join([strip(t.name) for t in c], " / ")
    end
    open(joinpath(dir, "values.csv"), "w") do io
        csvrow(io, hdr)
        for d in OLD.rows
            get(d, "testset", "") == "" &&
                (d["testset"] = pathat(get(d, "file", ""), get(d, "line", "")))
            csvrow(io, [get(d, h, "") for h in hdr])
        end
        n = 0
        for s in scans, k in keyed(vcat(s.consts, s.refs))
            k.key in OLD.keys && continue
            for (j, v) in enumerate(k.values)
                csvrow(io, [k.key, k.ref.model, k.ref.path, k.ref.acc, k.ref.variant,
                            length(k.values) == 1 ? 0 : j,
                            v, k.ref.atol, k.ref.rtol, "metida", s.file, k.ref.line])
            end
            n += 1
        end
        println(stderr, "новых ключей: ", n, ", сохранено прежних: ", length(OLD.keys))
    end
    dir
end

# перезапись тестового файла: литерал заменяется на вызов ref("ключ")
function rewrite(scan)
    lines = copy(scan.raw)
    for k in reverse(keyed(vcat(scan.consts, scan.refs)))
        r = k.ref
        span = join(lines[r.line:r.to], "\n")
        call = (length(k.values) == 1 ? "ref(\"" : "refv(\"") * k.key * "\")"
        new  = replace(span, r.litfull => (r.op == "=" ? "" : r.op * " ") * call * r.tail, count = 1)
        new == span && (@warn "литерал не найден" key = k.key line = r.line; continue)
        nl = split(new, "\n")
        splice!(lines, r.line:r.to, nl)
    end
    lines
end

#-------------------------------------------------------------------------------

scans = [scanfile(f) for f in FILES]
if "--write" in ARGS
    dir = writeall(scans)
    println("записано: ", dir)
    for s in scans
        out = joinpath(R, s.file)
        write(out, join(rewrite(s), "\n") * "\n")
        println("перезаписано: ", out)
    end
else
    for s in scans
        println("#"^90, "\n# ", s.file, ": моделей ", length(s.models),
                ", эталонов ", length(s.refs), "\n", "#"^90)
        for k in keyed(vcat(s.consts, s.refs))
            println(rpad(k.key, 52), " = ", length(k.values) == 1 ? k.values[1] :
                    "[" * string(length(k.values)) * " значений]",
                    "   atol=", k.ref.atol, "  стр.", k.ref.line)
        end
        println("\n--- именованные константы: ", length(s.consts), " ---")
        for c in s.consts; println("  ", c.name, " -> ", c.model, ".", c.acc); end
        println("\n--- модели ---")
        for m in s.models
            es = effects(m, s.covstrs)
            println(rpad(m.id, 40), rpad(purpose(m, s.refs), 10), rpad(m.data, 9),
                    join([e.side * ":" * e.structure * "(" * e.effect *
                          (isempty(e.subject) ? "" : "|" * e.subject) * ")" for e in es], "  "))
        end
    end
end

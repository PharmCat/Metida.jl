# Инициализация окружения для отдельных секций валидации, когда они включаются
# не через validation.jl, а по одной (например из validation_report.jmd).
#
# Пути берутся из ValidationPaths (paths.jl рядом), а не из dirname(@__FILE__):
# раньше path указывал на docs/validation, а test/testdata.jl ждёт каталог test/
# и падал на отсутствующих CSV.
if !isdefined(@__MODULE__, :ValidationPaths)
    include(joinpath(@__DIR__, "paths.jl"))
end
using Metida
using Test, CSV, DataFrames, StatsBase, PrettyTables, Distributions, LinearAlgebra,
    CategoricalArrays, Random, StableRNGs

# Легаси-файлы test/testdata.jl и test/references.jl строят пути через глобальную
# `path`, поэтому для них path обязан указывать на test/.
path = ValidationPaths.TEST_ROOT
const VALIDATION_OUTDIR = ValidationPaths.OUTDIR
outpath = ValidationPaths.outpath

# MixedModels нужна категория mm и одной сверке категории be, а наборы данных и
# словарь — всем категориям. Поэтому она загружается отдельно и под try: в одной
# строке `using` с остальными её отсутствие обрывало весь файл, и категории
# падали на `UndefVarError` по набору данных, ни разу не назвав причину.
# `@eval` здесь потому, что `using` допустим только на верхнем уровне, а внутри
# `try` его туда возвращает только eval.
const MM_AVAILABLE = try
    @eval import MixedModels
    true
catch err
    @warn "MixedModels недоступна: категории, которым она нужна, выполнены не будут" exception = err
    false
end
include(joinpath(ValidationPaths.TEST_ROOT, "testdata.jl"))

# Словарь эталонов нужен категории spss: раздел 8 validation_spss.jl читает через
# `ref` предельные средние, с которыми сверяется вывод SPSS. При запуске через
# test/runtests.jl словарь уже загружен, отдельно — нет, и категория падала на
# `UndefVarError: ref`.
#
# Условие: references.jl объявляет `const` (в том числе REFDIR), и повторное
# включение в том же сеансе — после runtests.jl, например — даёт ошибку
# переопределения константы. Имена ValidationPaths не импортируются в Main,
# чтобы не конфликтовать с его REFDIR.
isdefined(@__MODULE__, :REFVALUES) ||
    include(joinpath(ValidationPaths.TEST_ROOT, "references.jl"))

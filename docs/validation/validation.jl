# Runner валидационного отчёта Metida.jl.
#
# Запуск:
#   julia docs/validation/validation.jl [mm|be|spss|all]
#
# Без аргумента выполняются все категории (all). Каждая категория живёт в
# своём файле рядом: validation_mm.jl, validation_be.jl, validation_spss.jl.
# Файлов категорий этот runner не создаёт: если выбранный файл ещё не
# существует, категория честно помечается как пропущенная, а не падает.

include(joinpath(@__DIR__, "validation_init.jl"))

const CATEGORIES = Dict(
    "mm"   => "validation_mm.jl",
    "be"   => "validation_be.jl",
    "spss" => "validation_spss.jl",
)

function run_category(name::AbstractString)
    haskey(CATEGORIES, name) ||
        error("неизвестная категория \"$name\"; доступны: ",
              join(sort!(collect(keys(CATEGORIES))), ", "), ", all")
    file = joinpath(@__DIR__, CATEGORIES[name])
    if !isfile(file)
        println("== validation [", name, "]: ПРОПУЩЕНО — нет файла ",
                CATEGORIES[name])
        return false
    end
    println("== validation [", name, "]: ", CATEGORIES[name])
    try
        include(file)
    catch err
        println("== validation [", name, "]: ОШИБКА — ", err)
        return false
    end
    return true
end

selected = isempty(ARGS) ? ["all"] : ARGS
failed = String[]
for sel in selected
    if sel == "all"
        for name in sort!(collect(keys(CATEGORIES)))
            run_category(name) || push!(failed, name)
        end
    else
        run_category(sel) || push!(failed, sel)
    end
end

if !isempty(failed)
    println("Итог: не пройдены категории: ", join(failed, ", "))
    exit(1)
end
println("Итог: все выбранные категории выполнены")

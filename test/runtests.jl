# Metida
# Copyright © 2019-2020 Vladimir Arnautov aka PharmCat <mail@pharmcat.net>

using Metida, Test

try
    include("test.jl")
    include("validation_acceptance.jl")

    import Aqua

    @testset "Aqua                                                       " begin
        Aqua.test_all(Metida, piracies = false) # fix piracies with MetidaBase
    end
finally
    if haskey(ENV, "METIDA_VALIDATION_JOURNAL")
        logpath = ENV["METIDA_VALIDATION_JOURNAL"]
        mkpath(dirname(logpath))
        reflogwrite(logpath)
    end
end

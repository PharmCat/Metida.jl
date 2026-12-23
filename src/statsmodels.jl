
StatsModels.formula(lmm::LMM) = lmm.f

# CategoricalArrays 1 exposes levels as CategoricalVector, while the
# corresponding StatsModels constructors before 0.7.9 accept only Vector.
function StatsModels.ContrastsMatrix(matrix::M, coefnames::CategoricalVector,
        levels::Vector{T}, contrasts::C) where {M <: AbstractMatrix, T, C <: AbstractContrasts}
    return StatsModels.ContrastsMatrix(matrix, Vector(unwrap.(coefnames)), levels, contrasts)
end

function StatsModels.ContrastsMatrix(matrix::M, coefnames::CategoricalVector,
        levels::CategoricalVector, contrasts::C) where {M <: AbstractMatrix, C <: AbstractContrasts}
    return StatsModels.ContrastsMatrix(matrix, Vector(unwrap.(coefnames)),
        Vector(unwrap.(levels)), contrasts)
end

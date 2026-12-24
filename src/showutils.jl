function _compact_type_str(T)
    return string(T)
end

function _compact_type_str(T::Union)
    str = T >: Missing ? string(nonmissingtype(T)) * "?" : string(T)
    return replace(str, "Union" => "U")
end

function _show_cell_string(io::IO, value)
    context = IOContext(io, :compact => true, :limit => true)
    str = sprint(print, value; context = context)
    return sprint(escape_string, str, "", sizehint = lastindex(str))
end

function _aligned_cell(str::String, width::Int, alignment::Symbol)
    padding = " "^(width - textwidth(str))
    return alignment == :l ? str * padding : padding * str
end

function _show_table_row(io::IO, row, widths::Vector{Int}, alignment::Symbol)
    print(io, "  ")
    for j in eachindex(row)
        if j == length(row) && alignment == :l
            print(io, row[j])
        else
            print(io, _aligned_cell(row[j], widths[j], alignment))
        end
        j < length(row) && print(io, "   ")
    end
    println(io)
    return nothing
end

function _show_compact_rule(io::IO, widths::Vector{Int})
    print(io, " ")
    for j in eachindex(widths)
        print(io, "-"^(widths[j] + 2))
        j < length(widths) && print(io, " ")
    end
    println(io)
    return nothing
end

function _show_rows(io::IO, rows, widths::Vector{Int}, alignment::Symbol)
    for row in rows
        _show_table_row(io, row, widths, alignment)
    end
    return nothing
end

function _row_widths(rows, widths::Vector{Int})
    for row in rows
        for j in eachindex(row)
            widths[j] = max(widths[j], textwidth(row[j]))
        end
    end
    return widths
end

function _show_compact_table(io::IO, table; header = nothing)
    if isdefined(MetidaBase, :show_table)
        return MetidaBase.show_table(io, table; header = header,
            type_formatter = _compact_type_str, value_style = :compact,
            alignment = :right, border = :compact)
    end
    columns = Tables.columns(table)
    column_names = collect(Symbol, Tables.columnnames(columns))
    column_data = [Tables.getcolumn(columns, name) for name in column_names]
    nrow = isempty(column_data) ? 0 : length(first(column_data))
    rows = [[_show_cell_string(io, column_data[j][i]) for j in eachindex(column_data)]
            for i in 1:nrow]
    headers = Vector{Vector{String}}()
    if header === nothing
        push!(headers, string.(column_names))
        schema = Tables.schema(table)
        schema === nothing || push!(headers, _compact_type_str.(collect(schema.types)))
    else
        push!(headers, string.(header))
    end
    widths = zeros(Int, length(column_data))
    widths = _row_widths(headers, widths)
    widths = _row_widths(rows, widths)
    _show_compact_rule(io, widths)
    _show_rows(io, headers, widths, :r)
    _show_compact_rule(io, widths)
    _show_rows(io, rows, widths, :r)
    _show_compact_rule(io, widths)
    return nothing
end

function _show_borderless_table(io::IO, matrix::AbstractMatrix)
    if isdefined(MetidaBase, :show_table)
        return MetidaBase.show_table(io, matrix; types = nothing,
            value_style = :compact, alignment = :left, border = :none)
    end
    rows = [[_show_cell_string(io, matrix[i, j]) for j in axes(matrix, 2)]
            for i in axes(matrix, 1)]
    widths = _row_widths(rows, zeros(Int, size(matrix, 2)))
    _show_rows(io, rows, widths, :l)
    return nothing
end

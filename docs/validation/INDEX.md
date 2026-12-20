# Валидационный контур Metida.jl

Этот каталог — весь контур валидации: категории сверки с внешними
эталонами, драйвер отчёта, матрица трассируемости, реестр тестов,
генераторы эталонов и SPSS-синтаксис. Правила и рассуждения —
в `REGISTRY.md` (ручной документ); сводки, которые можно
пересобрать скриптом, — generated-артефакты и не редактируются
руками.

Пути и выходной каталог определяются `paths.jl` (ValidationPaths):
корень проекта, `test/`, словарь `test/references`, вывод
`docs/validation/output` (переопределяется `METIDA_VALIDATION_OUT`).

## Запуск

```
julia --project=docs docs/validation/validation.jl [mm|be|spss|all]
julia --project=docs docs/validation/make_validation_report.jl md
julia --project=docs docs/validation/traceability.jl
```

Вывод отчёта и артефактов — в `docs/validation/output`. Полный отчёт
запускает координатор; здесь документируется только порядок запуска.

## Файлы

| Файл | Роль | Как обновляется |
|---|---|---|
| `REGISTRY.md` | правила: раскладка тестов, словарь эталонов, границы переноса в SPSS, известные расхождения | вручную |
| `validation.jl` | runner категорий `mm`/`be`/`spss` | вручную |
| `validation_mm.jl`, `validation_be.jl`, `validation_spss.jl` | категории внешней сверки | вручную |
| `validation_init.jl`, `paths.jl` | окружение и пути | вручную |
| `make_validation_report.jl`, `validation_report.jmd`, `acceptance.jl` | сборка отчёта и вердикт | вручную |
| `traceability.jl` | матрица трассируемости из исходников тестов | вручную; вывод — в `docs/validation/output` |
| `make_references.jl` и `test/references.jl` | словарь эталонов `test/references` | вручную; единственный источник словаря — `test/references` |
| `lsmeans_probe.jl` и `test/regressions.jl` | пробы lsmeans и регрессионные сторожа | вручную |
| `make_spss.jl` | генератор SPSS-синтаксиса | вручную |
| `spss/INDEX.md` | сводка основного набора `.sps` | generated: `make_spss.jl --write` |
| `spss/api/INDEX.md` | сводка расширенного набора `.sps` | generated: `make_spss.jl --api --write` |
| `spss/*.sps`, `spss/api/*.sps` | синтаксис SPSS по моделям из словаря | generated теми же командами |
| `output/` | текущие отчёт, журналы и трассируемость | generated; не источник истины |

Синтаксис SPSS пишется для внешнего прогона; сам прогон в этом
контуре не выполняется и в документации не заявляется.

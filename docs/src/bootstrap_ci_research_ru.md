# Bootstrap-доверительные интервалы для малых выборок: методы, реализация и результаты

Документ описывает исследование интервалов для одномерного фиксированного эффекта гауссовой линейной смешанной модели. Основной вопрос: какой вариант bootstrap даёт корректное покрытие при малом числе независимых субъектов, а не только более узкий интервал.

## Production API

Рекомендуемый production-интервал для фиксированных коэффициентов: `confint(br; method = :studentized)` после `bootstrap(...; double = false)`. Для `double = true` тот же метод имеет статус experimental. Прежнее `method = :bp` сохранено для совместимости.

`calibrated_bootstrap` реализует classical double bootstrap с внутренней калибровкой coverage, а `indirect_bootstrap` — simulation-based bias correction. Оба имеют статус experimental и не являются специальными умолчаниями для малых выборок. Их статусы `:boundary`, `:fit_failure`, `:insufficient_replicates`, `:calibration_limit` и `:nonestimable` возвращают `(NaN, NaN)` и выводятся через `show`.

Production-валидация выполняется через `docs/validation/bootstrap_ci_production.jl` с режимами `selftest`, `external`, `pilot`, `confirm`, `verify`. Решение и фактические результаты фиксируются в `verification_gates.csv` и `decision.csv` после завершения соответствующего этапа.

## 1. Модель и единая нотация

Для субъекта `i=1,\ldots,G`:

```math
y_i=X_i\beta+Z_i u_i+\varepsilon_i,\qquad
u_i\sim(0,G_i),\quad \varepsilon_i\sim(0,R_i),
```

```math
V_i=\operatorname{Var}(y_i)=Z_iG_iZ_i'+R_i.
```

Параметры ковариации обозначены `\theta`; в Metida дисперсионные компоненты представлены как стандартные отклонения `\sigma`, а не как дисперсии `\sigma^2`. Целевой параметр — `\psi=c'\beta`, где `c` выбирает treatment/formulation contrast. Для заданного `\theta`:

```math
\widehat\beta=C(\theta)\sum_i X_i'V_i^{-1}y_i,\qquad
C(\theta)=\left(\sum_iX_i'V_i^{-1}X_i\right)^{-1},
```

```math
\widehat{\operatorname{SE}}(\widehat\psi)=\sqrt{c'C(\widehat\theta)c},\qquad
T=\frac{\widehat\psi-\psi}{\widehat{\operatorname{SE}}(\widehat\psi)}.
```

Все bootstrap-подгонки используют REML. Для studentized pivot обозначим `q_\alpha` эмпирический `\alpha`-квантиль распределения `T^*`. Тогда:

```math
CI_{1-\alpha}=\left[
\widehat\psi-q_{1-\alpha/2}\widehat{SE},
\widehat\psi-q_{\alpha/2}\widehat{SE}
\right].
```

Центральная оценка сама по себе не доказывает качество метода. Оценивались общее покрытие, ошибки по двум хвостам, длина, доступность и число отказов.

## 2. Parametric bootstrap

### 2.1. Parametric bootstrap-t, `pb_t`

**Реализация.** После подгонки модели полагают `\widehat G_i=G_i(\widehat\theta)`, `\widehat R_i=R_i(\widehat\theta)`. Для каждой реплики `b=1,\ldots,B`:

```math
u_i^{*(b)}\sim N(0,\widehat G_i),\qquad
\varepsilon_i^{*(b)}\sim N(0,\widehat R_i),
```

```math
y_i^{*(b)}=X_i\widehat\beta+Z_i u_i^{*(b)}+\varepsilon_i^{*(b)}.
```

Модель заново подгоняется, после чего вычисляются `\widehat\psi^{*(b)}` и `SE^{*(b)}`. Pivot:

```math
T^{*(b)}=\frac{\widehat\psi^{*(b)}-\widehat\psi}{SE^{*(b)}}.
```

Квантили `T^*` подставляются в общий studentized интервал.

**Обоснование.** При корректной параметрической модели bootstrap воспроизводит распределение оценки, включая неопределённость оценивания `\theta`. Studentization часто улучшает порядок ошибки по сравнению с простым percentile при регулярных условиях. Это асимптотическое, а не маловыборочное гарантированное свойство: граница пространства `\theta`, мало субъектов и неверная модель могут его нарушить.

**В исследовании.** `research/bootstrap_ci/methods.jl`: `ri_samples`, `ri_t_result`; repeated-вариант — `metida_methods.jl`: `repeated_samples`, `repeated_t_result`.

### 2.2. Percentile и basic, `pb_percentile`, `pb_basic`

Используются те же `\widehat\psi^{*(b)}`, но без стьюдентизации:

```math
CI_{\mathrm{percentile}}=
\left[q_{\alpha/2}(\widehat\psi^*),q_{1-\alpha/2}(\widehat\psi^*)\right],
```

```math
CI_{\mathrm{basic}}=
\left[2\widehat\psi-q_{1-\alpha/2}(\widehat\psi^*),
2\widehat\psi-q_{\alpha/2}(\widehat\psi^*)\right].
```

**Обоснование.** Percentile отражает форму bootstrap-распределения; basic обращает его смещение относительно исходной оценки. При асимметрии и смещении они могут быть полезны, но не используют изменение SE между репликами и обычно имеют менее точный порядок покрытия.

**В исследовании.** `percentile_interval`, `basic_interval` в `methods.jl`.

### 2.3. BCa, `pb_bca`

BCa добавляет поправку смещения `z_0` и ускорение `a`. В реализации используется устойчивый к вырождению частоте вариант:

```math
z_0=\Phi^{-1}\left(\frac{\#\{\widehat\psi^*<\widehat\psi\}+0,5}{B+1}\right).
```

Пусть `\widehat\psi_{(-i)}` — оценка после удаления субъекта `i`, `\bar\psi_{(\cdot)}` — среднее jackknife-оценок:

```math
a=\frac{\sum_i(\bar\psi_{(\cdot)}-\widehat\psi_{(-i)})^3}
{6\left[\sum_i(\bar\psi_{(\cdot)}-\widehat\psi_{(-i)})^2\right]^{3/2}}.
```

Для `z_\alpha=\Phi^{-1}(\alpha)` скорректированная вероятность квантили:

```math
\alpha_{\mathrm{adj}}=\Phi\left(z_0+
\frac{z_0+z_\alpha}{1-a(z_0+z_\alpha)}\right).
```

Интервал строится из квантилей `\widehat\psi^*` на уровнях `\alpha_{\mathrm{adj}}`.

**Обоснование.** BCa учитывает смещение и непостоянство skewness и при регулярности имеет высокий асимптотический порядок точности. При малом `G` jackknife нестабилен, а на границе пространства параметров поправка может быть неопределённой или экстремальной.

**В исследовании.** `bca_interval`, `ri_jackknife`, `repeated_jackknife`; удаляется целый субъект, а не отдельное наблюдение.

## 3. Двухэтапный параметрический вариант Metida, `metida2s_t`, `metida2s_percentile`

Это реализация текущего `Metida.bootstrap(..., double=true)`, а не classical double bootstrap.

**Стадия I.** Из исходной fitted LMM генерируются `B` datasets. После каждой подгонки сохраняется `\widehat\theta^{*(b)}`.

**Стадия II.** Для каждого `\widehat\theta^{*(b)}` генерируется одна выборка:

```math
y_i^{**(b)}\sim N\left(X_i\widehat\beta,
V_i(\widehat\theta^{*(b)})\right).
```

Она снова подгоняется; по `\widehat\psi^{**(b)}` и `SE^{**(b)}` строятся studentized или percentile интервалы.

**Обоснование.** Схема отдельно передаёт неопределённость covariance parameters во вторую стадию. При одной вторичной выборке на каждый `\theta^*` это особый двухэтапный алгоритм; внутренней калибровки уровня доверия, характерной для classical double bootstrap, нет.

**В исследовании.** Random-intercept версия — `ri_metida_two_stage`; фактическая Metida-версия — `repeated_two_stage` в `metida_methods.jl`.

## 4. Residual / semiparametric two-stage bootstrap, `residual_t`, `residual_percentile`

Сначала вычисляются BLUP случайных эффектов и условные остатки:

```math
\widetilde u_i=\widehat G_iZ_i'\widehat V_i^{-1}(y_i-X_i\widehat\beta),
```

```math
\widetilde e_i=y_i-X_i\widehat\beta-Z_i\widetilde u_i.
```

Для сохранения структуры `R_i` остатки whitening:

```math
\widehat R_i=L_iL_i',\qquad
\widetilde\eta_i=L_i^{-1}\widetilde e_i.
```

Векторы `\widetilde u_i` центрируются и масштабируются к fitted `G`; pooled `\widetilde\eta` центрируются и масштабируются к единичной дисперсии. Затем random-effect vectors ресэмплируются по субъектам, innovations — из общего пула с возвращением:

```math
y_i^*=X_i\widehat\beta+Z_i u_i^*+L_i\eta_i^*.
```

После каждой реплики модель подгоняется; используются studentized или percentile интервалы.

**Обоснование.** Схема сохраняет иерархию и fitted covariance, но заменяет нормальное распределение эмпирическим. Она менее параметрична по форме ошибок. При малом `G` эмпирическое распределение random effects само оценено нестабильно, а BLUP shrinkage искажает его дисперсию; масштабирование лишь частично компенсирует это.

**В исследовании.** `ri_residual` в `fast_core.jl`; `repeated_residual_source`, `repeated_residual_response` в `metida_methods.jl`.

## 5. Two-stage wild bootstrap, `wild_rademacher_t`, `wild_webb_t`

### 5.1. Ограничение нулевой гипотезы

Для `\psi_0` (в симуляциях `\psi_0=0`) строится ограниченная оценка при тех же `\widehat\theta`:

```math
\widehat\beta_0=\widehat\beta-
\widehat C c(c'\widehat C c)^{-1}(c'\widehat\beta-\psi_0).
```

По ней вычисляются `\widetilde u_{i0}` и whitened residuals `\widetilde\eta_{i0}`.

### 5.2. Веса и генерация

Независимые веса субъекта `w_i` и наблюдения `v_{ij}` имеют `E(w)=E(v)=0`, `Var(w)=Var(v)=1`. Генерация:

```math
y_i^0=X_i\widehat\beta_0+
Z_i(w_i\widetilde u_{i0})+
L_i(v_i\odot\widetilde\eta_{i0}),
```

где `\odot` — покомпонентное произведение.

Rademacher:

```math
w=\pm1\quad\text{с вероятностью }1/2.
```

Webb weights с вероятностью `1/6` каждый:

```math
\left\{-\sqrt{3/2},-1,-\sqrt{1/2},
\sqrt{1/2},1,\sqrt{3/2}\right\}.
```

### 5.3. Интервал

Поскольку данные сгенерированы при `H_0`, pivot центрируется на `\psi_0`, а не на unrestricted `\widehat\psi`:

```math
T^*=\frac{\widehat\psi^*-\psi_0}{SE^*}.
```

Его квантили используются для инверсии studentized интервала. Это различие является обязательным: центрирование на `\widehat\psi` создаёт искусственное смещение и было исправлено после pilot с последующим полным пересчётом wild-результатов.

**Обоснование.** Wild weights не требуют нормальности ошибок и сохраняют форму fitted residuals. Rademacher даёт симметричное распределение, Webb — больше массы в хвостах и может быть полезен при очень малом числе кластеров. Конечное число возможных весов, shrinkage BLUP и несоответствие fitted covariance ограничивают точность при малых `G`.

**В исследовании.** `ri_wild`, `ri_weight`; `repeated_wild_response`. Rademacher дополнительно проверялся полным перечислением комбинаций весов на малом примере. Использованный двухэтапный LMM-вариант не тождествен econometric wild cluster bootstrap из `boottest`.

## 6. Cluster/case bootstrap, `cluster_t`, `cluster_percentile`

Субъекты ресэмплируются целиком с возвращением. Каждый повторный субъект получает новый идентификатор, чтобы модель рассматривала его как независимый кластер. Сохраняются все `X_i,y_i` и структура наблюдений внутри субъекта. Для повторно подобранных данных модель подгоняется, затем используется studentized или percentile интервал.

**Обоснование.** При независимых одинаково распределённых кластерах и `G\to\infty` метод непараметрически воспроизводит variability между кластерами. При малом `G` число уникальных субъектов мало, распределение грубо дискретно, а некоторые categorical terms исчезают. Такие реплики учитывались как failures и входили в availability.

**В исследовании.** `ri_cluster`; `repeated_cluster_data`. Ошибки построения модели и оптимизатора не удаляются молча.

## 7. Classical double bootstrap, `double_t`

Это вложенная калибровка studentized интервала, отличная от `metida2s`.

1. Из исходной fitted модели генерируется outer sample `b=1,\ldots,B_1`; модель подгоняется, получая `\widehat\psi_b^*`, `SE_b^*`.
2. Из каждой outer-модели генерируются `B_2` inner samples. По ним строится inner bootstrap-t интервал при калибруемом `\alpha`.
3. Для каждого `\alpha` на сетке из 30 log-spaced точек `[0,001;0,4]` оценивается, как часто inner-интервал покрывает `\widehat\psi` исходной модели — истинное значение в outer-мире.
4. Находится `\alpha^*`, дающее outer coverage `0,95`. Затем применяется outer pivot:

```math
T_b^*=\frac{\widehat\psi_b^*-\widehat\psi}{SE_b^*},
```

и итоговый интервал строится с `\alpha^*` вместо `0,05`.

**Обоснование.** Второй уровень оценивает ошибку уровня первого bootstrap и может улучшить порядок покрытия. Цена — `B_1B_2` подгонок на каждый dataset и дополнительная Monte Carlo-неопределённость калибровки. Сетка и её границы сохраняются в `adjusted_alpha` и `status`.

**В исследовании.** `ri_double_bootstrap`; `repeated_double` реализован, но repeated confirm не запускался из-за стоимости. Основной бюджет: `B_1=199`, `B_2=99`; sensitivity: `399×199`.

## 8. Indirect inference / simulation-based bias correction, `indirect_t`

Пусть `\gamma` — значение целевого коэффициента в симуляционной модели, а `\bar\psi^*(\gamma)` — среднее оценок по `B` parametric samples при фиксированных `\widehat\theta`. Выполняется итерация:

```math
\gamma_{k+1}=\gamma_k+
\left(\widehat\psi-\bar\psi^*(\gamma_k)\right).
```

Она пытается найти `\gamma_\infty`, при котором среднее симулированного estimator совпадает с наблюдаемой оценкой. Остановка: `|\gamma_{k+1}-\gamma_k|\leq0,001\,SE`, максимум три итерации. Затем генерируется новая выборка при `\gamma_\infty`:

```math
T^*=\frac{\widehat\psi^*-\gamma_\infty}{SE^*}.
```

Квантили этого распределения используются в studentized интервале для наблюдаемой `\widehat\psi`. Сохраняются полная поправка `\gamma_\infty-\widehat\psi`, число итераций и статус калибровки.

**Обоснование.** Indirect inference подбирает параметры генератора так, чтобы auxiliary statistic воспроизводила наблюдаемую. Это устраняет смещение estimator относительно simulation DGP. Для линейного fixed effect в корректно заданной LMM estimator обычно несмещён, поэтому большого улучшения ожидать не следует. Калибровался только целевой коэффициент; covariance parameters оставались fitted, поэтому это ограниченный exploratory-вариант.

**В исследовании.** `indirect_fit` в `indirect.jl`; `repeated_indirect_fit` в `indirect_repeated.jl`.

## 9. Аналитические ориентиры

Satterthwaite и Kenward–Roger использовались как reference, а не как bootstrap-кандидаты:

```math
CI=\widehat\psi\pm t_{1-\alpha/2,\nu}\widehat{SE}.
```

Для Satterthwaite `\nu` оценивается через производные `c'C(\theta)c` и inverse REML Hessian `A`:

```math
\nu=\frac{2(c'C(\widehat\theta)c)^2}{g'Ag},\qquad
g=\nabla_\theta(c'C(\theta)c).
```

KR применяет adjusted covariance и соответствующие denominator degrees of freedom. Реализация — `ri_analytic` в `methods.jl` и `analytic_reference.jl`.

REB0/REB1/REB2 выполнялись только в R `lmeresampler` для внешнего сравнения. Соответствующего Julia-кандидата в рейтинге не было, поэтому REB не включён в выводы о лучшем методе.

## 10. Программа симуляции

### 10.1. Random-intercept core

Истинная модель:

```math
y_{ij}=\beta_0+\beta_1 treatment_{ij}+u_i+\varepsilon_{ij},
\qquad \beta_0=\beta_1=0,
```

```math
\sigma_e=1,\qquad
\sigma_u=\sqrt{\frac{ICC}{1-ICC}}.
```

Treatment чередуется внутри субъекта; стартовый уровень зависит от номера субъекта. Базовое `m=4`, независимые субъекты `G=6,12,24`; `G=48` — reference.

Primary-сценарии:

- normal `G=6,12,24`, `ICC=0,5`;
- `ICC=0,1` и `0,9` при `G=12`;
- standardized `t_5` при `G=6,12`;
- centered lognormal с единичной дисперсией;
- `0,9N(0,1)+0,1N(0,25)`, масштабированное смесью с дисперсией `3,4`;
- детерминированный unbalanced дизайн с двумя–четырьмя наблюдениями;
- heteroskedastic residuals, зависящие от treatment и нормированные на RMS=1;
- boundary `\sigma_u=0`.

Secondary: `G=48`, `m=2`, `m=8`.

### 10.2. Repeated/crossover

Используется модель `var ~ sequence + period + formulation`, CSH random effects и DIAG repeated errors. Параметры:

```math
\theta=(0,4555843;\ 0,3676562;\ \rho;\ 0,1436824;\ 0,2056574).
```

Сценарии: `G=6,12,24` и `\rho=0,8,0,99,1,0`; истинные fixed effects равны нулю. Основной contrast — formulation.

### 10.3. Быстрый REML для random-intercept

Для `V_i=\sigma_e^2(I+\delta J_{m_i})`, `\delta=\sigma_u^2/\sigma_e^2`:

```math
A(\delta)=\sum_i\left(X_{ci}'X_{ci}+
\frac{m_i\bar x_i\bar x_i'}{1+m_i\delta}\right),
```

```math
q(\delta)=q_w+\sum_i\frac{m_i\bar y_i^2}{1+m_i\delta}
-b(\delta)'\widehat\beta(\delta).
```

Профильная оценка `\widehat\sigma_e^2=q/(N-p)`, а одномерный критерий оптимизируется по `\delta` методом Brent:

```math
(N-p)\log\widehat\sigma_e^2+
\sum_i\log(1+m_i\delta)+\log\det A(\delta).
```

Достаточные статистики вычисляются один раз на dataset. Реализация — `ri_fit` в `fast_core.jl`; она сверена с Metida, MixedModels.jl и R/lme4 и не изменяет пакет.

### 10.4. Бюджеты и воспроизводимость

| Этап | Outer datasets `N` | Bootstrap |
|---|---:|---:|
| Pilot | 500 на сценарий | `B=199`; double `99×49` |
| Confirm primary | 10 000 | `B=999` |
| Confirm secondary | 2 000 | `B=999` |
| Classical double confirm | 2 000 на трёх normal-сценариях | `199×99` |
| Nonnested sensitivity | 2 000 на `G=6,12` | `B=1999` |
| Double sensitivity | 500 на `G=6,12` | `399×199` |
| Repeated pilot | 500 на каждый из 9 сценариев | `B=199` |

Seed dataset: `offset + scenario_index×1_000_000 + replicate`; pilot и confirm имеют разные offsets. Все методы получают один и тот же outer dataset. Raw CSV содержит estimate, SE, endpoints, coverage, обе хвостовые ошибки, длину, availability, failures, boundary, время и калибровочные параметры. Resume сохраняет только полные replicates.

### 10.5. Показатели и критерий выбора

- empirical coverage и двусторонний 95% Wilson CI;
- `P(\psi<lower)` и `P(\psi>upper)`;
- средняя и медианная длина;
- availability, outer/bootstrap failures, boundary rate, runtime;
- paired differences против `pb_t` на общих datasets с поправкой Holm.

Рабочая зона: availability ≥99%, coverage `[0,94;0,96]`, каждая хвостовая ошибка `[0,02;0,03]`. Основной ranking — наихудшая absolute coverage error по primary. Различия меньше Monte Carlo-неопределённости не объявляются победой.

## 11. Проверки реализации

1. **Numerical self-tests, 44/44 PASS:** REML против Metida и MixedModels.jl, restricted `\beta_0`, моменты Webb, моменты генератора, studentized endpoints, calibration alpha, unbalanced generation, indirect inference.
2. **Exact enumeration:** для малого примера полностью перечислены Rademacher weights; среднее response совпало с restricted mean.
3. **Независимый R oracle:** observed `\beta`, SE, `\sigma_u`, `\sigma_e` совпали с `lme4`; parametric и case bootstrap по 2000 реплик прошли заранее заданные распределительные gates против `lmeresampler`. Wild отличается ожидаемо: исследовательский вариант null-imposed, R-вариант unrestricted.
4. **Mutation checks, 6/6 PASS:** сужение CI ухудшает coverage, удаление replicates уменьшает availability, инверсия coverage обнаруживается paired analysis.
5. **Raw gates:** отсутствие дублей, согласованность coverage, длины, хвостов и диапазона calibrated alpha; 90/90 на confirm и 54/54 на combined repeated.
6. **Стандартный `Pkg.test()`: PASS**, включая regression guards, acceptance и Aqua.
7. **Разбор дефекта:** pilot выявил неверное центрирование wild pivot. После исправления на `(β^*−β_0)/SE^*` добавлены regression checks, все wild-строки пересчитаны с теми же seed.

## 12. Результаты и выводы

### 12.1. Краткий вывод

Для фиксированного treatment effect в гауссовой random-intercept LMM практический выбор по этому исследованию — **parametric bootstrap-t (`pb_t`)**. **Residual/semiparametric bootstrap-t (`residual_t`)** дал практически эквивалентный результат.

Только эти два метода выполнили все заранее заданные условия рабочей зоны по всем 12 primary сценариям. Их наихудшие ошибки coverage — `0,0087` и `0,0090`; разница `0,0003` не позволяет объявить одного победителя.

На трёх нормальных сценариях `G=6,12,24` Rademacher и Webb wild-t формально немного лучше по наихудшей ошибке (`0,0071` и `0,0078` против `0,0085` у `pb_t`), но paired differences с `pb_t` после поправки Holm не показали статистически подтверждённого преимущества. Поэтому wild-t является разумной альтернативой, а не доказанным лучшим методом.

`indirect_t` вёл себя почти как `pb_t`, преимущества не дал. Классический double bootstrap был дороже и шире, а на `G=24` дал coverage `0,962`; по совокупности он не рекомендуется как default. Percentile, basic, BCa и cluster/case bootstrap заметно недопокрывали при малых `G`.

### 12.2. Нормальные random-intercept сценарии

| Сценарий | Метод | N | Coverage | 95% Wilson CI | Нижняя | Верхняя | Длина |
|---|---|---|---|---|---|---|---|
| ri_n6_normal_i50 | pb_t | 10000 | 0.9415 | [0.9367; 0.9459] | 0.0292 | 0.0293 | 1.576 |
| ri_n6_normal_i50 | residual_t | 10000 | 0.9418 | [0.9370; 0.9462] | 0.0289 | 0.0293 | 1.578 |
| ri_n6_normal_i50 | wild_rademacher_t | 10000 | 0.9429 | [0.9382; 0.9473] | 0.0281 | 0.0290 | 1.572 |
| ri_n6_normal_i50 | wild_webb_t | 10000 | 0.9422 | [0.9375; 0.9466] | 0.0284 | 0.0294 | 1.567 |
| ri_n6_normal_i50 | indirect_t | 10000 | 0.9415 | [0.9367; 0.9459] | 0.0291 | 0.0294 | 1.576 |
| ri_n6_normal_i50 | double_t | 2000 | 0.9495 | [0.9390; 0.9583] | 0.0285 | 0.0220 | 1.765 |
| ri_n12_normal_i50 | pb_t | 10000 | 0.9494 | [0.9449; 0.9535] | 0.0267 | 0.0239 | 1.073 |
| ri_n12_normal_i50 | residual_t | 10000 | 0.9484 | [0.9439; 0.9526] | 0.0270 | 0.0246 | 1.074 |
| ri_n12_normal_i50 | wild_rademacher_t | 10000 | 0.9490 | [0.9445; 0.9531] | 0.0270 | 0.0240 | 1.070 |
| ri_n12_normal_i50 | wild_webb_t | 10000 | 0.9467 | [0.9421; 0.9509] | 0.0276 | 0.0257 | 1.069 |
| ri_n12_normal_i50 | indirect_t | 10000 | 0.9484 | [0.9439; 0.9526] | 0.0267 | 0.0249 | 1.073 |
| ri_n12_normal_i50 | double_t | 2000 | 0.9520 | [0.9417; 0.9605] | 0.0280 | 0.0200 | 1.170 |
| ri_n24_normal_i50 | pb_t | 10000 | 0.9480 | [0.9435; 0.9522] | 0.0260 | 0.0260 | 0.740 |
| ri_n24_normal_i50 | residual_t | 10000 | 0.9479 | [0.9434; 0.9521] | 0.0262 | 0.0259 | 0.741 |
| ri_n24_normal_i50 | wild_rademacher_t | 10000 | 0.9478 | [0.9433; 0.9520] | 0.0266 | 0.0256 | 0.740 |
| ri_n24_normal_i50 | wild_webb_t | 10000 | 0.9473 | [0.9427; 0.9515] | 0.0265 | 0.0262 | 0.740 |
| ri_n24_normal_i50 | indirect_t | 10000 | 0.9470 | [0.9424; 0.9512] | 0.0265 | 0.0265 | 0.741 |
| ri_n24_normal_i50 | double_t | 2000 | 0.9620 | [0.9527; 0.9695] | 0.0230 | 0.0150 | 0.800 |

Double имеет `N=2_000`, остальные строки — `N=10_000`. При `G=24` положительная разница coverage double против `pb_t` осталась значимой после Holm (`p=0,030`), что соответствует избыточному покрытию и большей длине.

### 12.3. Ranking по всем primary сценариям

| Метод | Полный набор | Рабочая зона | Max abs error | Mean abs error | Длина | Min availability |
|---|---|---|---|---|---|---|
| pb_t | да | да | 0.0087 | 0.0038 | 1.087 | 1.0000 |
| residual_t | да | да | 0.0090 | 0.0038 | 1.086 | 1.0000 |
| indirect_t | да | нет | 0.0088 | 0.0041 | 1.087 | 1.0000 |
| metida2s_t | да | нет | 0.0101 | 0.0044 | 1.084 | 1.0000 |
| wild_webb_t | да | нет | 0.0106 | 0.0052 | 1.074 | 1.0000 |
| wild_rademacher_t | да | нет | 0.0110 | 0.0044 | 1.076 | 1.0000 |
| pb_basic | да | нет | 0.0306 | 0.0147 | 1.030 | 1.0000 |
| pb_percentile | да | нет | 0.0309 | 0.0144 | 1.030 | 1.0000 |
| pb_bca | да | нет | 0.0346 | 0.0203 | 1.035 | 1.0000 |
| metida2s_percentile | да | нет | 0.0359 | 0.0171 | 1.018 | 1.0000 |
| residual_percentile | да | нет | 0.0371 | 0.0187 | 1.012 | 1.0000 |
| cluster_t | да | нет | 0.0568 | 0.0333 | 1.097 | 1.0000 |
| cluster_percentile | да | нет | 0.0675 | 0.0400 | 0.989 | 1.0000 |
| double_t | нет | нет | — | — | — | 0.0000 |

`double_t` неполный в этой таблице, поскольку выполнялся только на трёх нормальных сценариях; его сравнение приведено отдельно ниже.

`indirect_t` формально не вошёл в рабочую зону только потому, что верхняя хвостовая ошибка в heteroskedastic сценарии составила `0,0304` при границе `0,03`. По coverage и длине он почти совпадает с `pb_t`; это не свидетельствует о практически важном ухудшении.

### 12.4. Ranking на трёх нормальных сценариях, где выполнялся double

| Метод | Рабочая зона | Max abs error | Mean abs error | Длина |
|---|---|---|---|---|
| wild_rademacher_t | да | 0.0071 | 0.0034 | 1.127 |
| wild_webb_t | да | 0.0078 | 0.0046 | 1.125 |
| residual_t | да | 0.0082 | 0.0040 | 1.131 |
| pb_t | да | 0.0085 | 0.0037 | 1.130 |
| indirect_t | да | 0.0085 | 0.0044 | 1.130 |
| metida2s_t | нет | 0.0101 | 0.0044 | 1.125 |
| double_t | нет | 0.0120 | 0.0048 | 1.245 |
| pb_basic | нет | 0.0306 | 0.0165 | 1.059 |
| pb_percentile | нет | 0.0309 | 0.0171 | 1.059 |
| pb_bca | нет | 0.0342 | 0.0195 | 1.064 |
| metida2s_percentile | нет | 0.0359 | 0.0202 | 1.042 |
| residual_percentile | нет | 0.0371 | 0.0216 | 1.040 |
| cluster_t | нет | 0.0507 | 0.0275 | 1.133 |
| cluster_percentile | нет | 0.0675 | 0.0409 | 1.022 |

### 12.5. Robustness: coverage по нестандартным сценариям

| Сценарий | Метод | Coverage | Нижняя | Верхняя | Длина |
|---|---|---|---|---|---|
| ri_n12_normal_i10 | pb_t | 0.9484 | 0.0255 | 0.0261 | 0.896 |
| ri_n12_normal_i10 | residual_t | 0.9473 | 0.0263 | 0.0264 | 0.896 |
| ri_n12_normal_i10 | wild_rademacher_t | 0.9451 | 0.0272 | 0.0277 | 0.882 |
| ri_n12_normal_i10 | wild_webb_t | 0.9458 | 0.0271 | 0.0271 | 0.881 |
| ri_n12_normal_i10 | indirect_t | 0.9473 | 0.0263 | 0.0264 | 0.896 |
| ri_n12_normal_i90 | pb_t | 0.9443 | 0.0288 | 0.0269 | 1.147 |
| ri_n12_normal_i90 | residual_t | 0.9455 | 0.0278 | 0.0267 | 1.147 |
| ri_n12_normal_i90 | wild_rademacher_t | 0.9432 | 0.0286 | 0.0282 | 1.144 |
| ri_n12_normal_i90 | wild_webb_t | 0.9418 | 0.0295 | 0.0287 | 1.143 |
| ri_n12_normal_i90 | indirect_t | 0.9447 | 0.0284 | 0.0269 | 1.147 |
| ri_n6_t5_i50 | pb_t | 0.9452 | 0.0274 | 0.0274 | 1.532 |
| ri_n6_t5_i50 | residual_t | 0.9460 | 0.0278 | 0.0262 | 1.527 |
| ri_n6_t5_i50 | wild_rademacher_t | 0.9439 | 0.0283 | 0.0278 | 1.508 |
| ri_n6_t5_i50 | wild_webb_t | 0.9436 | 0.0284 | 0.0280 | 1.502 |
| ri_n6_t5_i50 | indirect_t | 0.9450 | 0.0279 | 0.0271 | 1.531 |
| ri_n12_t5_i50 | pb_t | 0.9511 | 0.0241 | 0.0248 | 1.055 |
| ri_n12_t5_i50 | residual_t | 0.9502 | 0.0239 | 0.0259 | 1.054 |
| ri_n12_t5_i50 | wild_rademacher_t | 0.9491 | 0.0243 | 0.0266 | 1.045 |
| ri_n12_t5_i50 | wild_webb_t | 0.9470 | 0.0260 | 0.0270 | 1.044 |
| ri_n12_t5_i50 | indirect_t | 0.9513 | 0.0241 | 0.0246 | 1.055 |
| ri_n12_lognormal_i50 | pb_t | 0.9530 | 0.0240 | 0.0230 | 0.940 |
| ri_n12_lognormal_i50 | residual_t | 0.9510 | 0.0255 | 0.0235 | 0.928 |
| ri_n12_lognormal_i50 | wild_rademacher_t | 0.9456 | 0.0270 | 0.0274 | 0.882 |
| ri_n12_lognormal_i50 | wild_webb_t | 0.9451 | 0.0280 | 0.0269 | 0.884 |
| ri_n12_lognormal_i50 | indirect_t | 0.9517 | 0.0250 | 0.0233 | 0.940 |
| ri_n12_contaminated_i50 | pb_t | 0.9445 | 0.0280 | 0.0275 | 0.997 |
| ri_n12_contaminated_i50 | residual_t | 0.9430 | 0.0287 | 0.0283 | 0.988 |
| ri_n12_contaminated_i50 | wild_rademacher_t | 0.9390 | 0.0310 | 0.0300 | 0.963 |
| ri_n12_contaminated_i50 | wild_webb_t | 0.9394 | 0.0315 | 0.0291 | 0.963 |
| ri_n12_contaminated_i50 | indirect_t | 0.9455 | 0.0277 | 0.0268 | 0.997 |
| ri_n12_unbalanced_i50 | pb_t | 0.9476 | 0.0265 | 0.0259 | 1.189 |
| ri_n12_unbalanced_i50 | residual_t | 0.9465 | 0.0267 | 0.0268 | 1.190 |
| ri_n12_unbalanced_i50 | wild_rademacher_t | 0.9465 | 0.0258 | 0.0277 | 1.180 |
| ri_n12_unbalanced_i50 | wild_webb_t | 0.9464 | 0.0262 | 0.0274 | 1.179 |
| ri_n12_unbalanced_i50 | indirect_t | 0.9460 | 0.0262 | 0.0278 | 1.189 |
| ri_n12_heteroskedastic_i50 | pb_t | 0.9413 | 0.0292 | 0.0295 | 1.068 |
| ri_n12_heteroskedastic_i50 | residual_t | 0.9410 | 0.0297 | 0.0293 | 1.066 |
| ri_n12_heteroskedastic_i50 | wild_rademacher_t | 0.9460 | 0.0264 | 0.0276 | 1.097 |
| ri_n12_heteroskedastic_i50 | wild_webb_t | 0.9446 | 0.0273 | 0.0281 | 1.094 |
| ri_n12_heteroskedastic_i50 | indirect_t | 0.9412 | 0.0284 | 0.0304 | 1.067 |
| ri_n12_zero_random | pb_t | 0.9518 | 0.0252 | 0.0230 | 0.836 |
| ri_n12_zero_random | residual_t | 0.9522 | 0.0249 | 0.0229 | 0.836 |
| ri_n12_zero_random | wild_rademacher_t | 0.9514 | 0.0248 | 0.0238 | 0.824 |
| ri_n12_zero_random | wild_webb_t | 0.9519 | 0.0246 | 0.0235 | 0.824 |
| ri_n12_zero_random | indirect_t | 0.9523 | 0.0252 | 0.0225 | 0.836 |

### 12.6. Repeated/crossover pilot

| Метод | Рабочая зона | Max abs error | Mean abs error | Длина | Min availability |
|---|---|---|---|---|---|
| wild_rademacher_t | нет | 0.0342 | 0.0158 | 0.320 | 0.9980 |
| residual_t | нет | 0.0342 | 0.0140 | 0.321 | 0.9980 |
| pb_t | нет | 0.0362 | 0.0163 | 0.318 | 0.9980 |
| indirect_t | нет | 0.0363 | 0.0156 | 0.317 | 0.9960 |
| metida2s_t | нет | 0.0382 | 0.0145 | 0.317 | 0.9940 |
| metida2s_percentile | нет | 0.0482 | 0.0210 | 0.296 | 0.9940 |
| wild_webb_t | нет | 0.0562 | 0.0185 | 0.317 | 0.9980 |
| pb_basic | нет | 0.0602 | 0.0294 | 0.283 | 0.9980 |
| pb_percentile | нет | 0.0622 | 0.0272 | 0.283 | 0.9980 |
| pb_bca | нет | 0.0702 | 0.0312 | 0.284 | 0.9980 |
| residual_percentile | нет | 0.0863 | 0.0356 | 0.270 | 0.9980 |
| cluster_t | нет | 0.1023 | 0.0419 | 0.323 | 0.9980 |
| cluster_percentile | нет | 0.1664 | 0.0744 | 0.247 | 0.9980 |

Здесь `N=500`, поэтому ranking предварительный. Rademacher, residual-t, parametric-t и indirect-t близки; при `G=6` все методы имели заметные ошибки coverage или хвостов. Nested double для repeated не выполнялся из-за вычислительной стоимости.

### 12.7. Аналитический reference, `N=500`

| Сценарий | Метод | N | Coverage | Нижняя | Верхняя | Длина |
|---|---|---|---|---|---|---|
| ri_n6_normal_i50 | analytic_satter | 500 | 0.9300 | 0.0300 | 0.0400 | 1.478 |
| ri_n6_normal_i50 | analytic_kr | 500 | 0.9460 | 0.0240 | 0.0300 | 1.589 |
| ri_n12_normal_i50 | analytic_satter | 500 | 0.9420 | 0.0320 | 0.0260 | 1.033 |
| ri_n12_normal_i50 | analytic_kr | 500 | 0.9460 | 0.0300 | 0.0240 | 1.070 |
| ri_n24_normal_i50 | analytic_satter | 500 | 0.9520 | 0.0240 | 0.0240 | 0.733 |
| ri_n24_normal_i50 | analytic_kr | 500 | 0.9540 | 0.0240 | 0.0220 | 0.745 |

KR на нормальных random-intercept сценариях конкурентоспособен, но этот reference имеет меньший `N` и не включён в общий confirm-ranking.

### 12.8. Sensitivity к числу bootstrap-реплик

- Для невложенных методов при переходе `B=999 → 1999` максимальное изменение coverage на общих datasets: **0.0035**.
- Для classical double при `199×99 → 399×199`: максимальное изменение coverage — **0.0040**, а максимальное среднее изменение двух endpoints — **0.253**.

Coverage невложенных методов устойчив. Для double endpoints и длина заметно зависят от вложенного Monte Carlo-бюджета, несмотря на стабильность coverage.

### 12.9. Границы вывода

Вывод относится к одномерному фиксированному эффекту гауссовой LMM и исследованным размерам/распределениям. Он не распространяется на variance components, random-effect predictions, GLMM или другие estimands. Wild bootstrap использовался в конкретном двухэтапном null-imposed варианте; другие реализации могут дать другие результаты. REB выполнялся только как R-oracle sensitivity и не входил в рейтинг Julia-кандидатов. Для repeated/crossover нужен confirm с большим `N` перед практической рекомендацией.

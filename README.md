# Benchmark de esteatosis en ecografia en modo B

Evaluacion comparativa interna con 55 pacientes y 550 imagenes de la cohorte
publica de Byra. El protocolo congelado emplea cinco particiones externas y
tres internas, con agrupacion por paciente. Los resultados de esta cohorte no
constituyen una validacion externa.

## Control de reproduccion del Anexo E

En un clon limpio de la revision aprobada, abrir PowerShell en la raiz.
Se necesita Git, Python 3.9 de 64 bits y acceso a los repositorios de
dependencias y a Zenodo. Para repetir el control no se requiere GPU.
La ejecucion exige un commit para registrar la version del codigo.

```powershell
py -3.9 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
$requirements = 'requirements-closure-cpu.txt'
& $python -m pip --no-cache-dir install -r $requirements
& $python -m pip install --no-deps -e .
.\datasets\bootstrap_core_data.ps1 -DatasetId byra_2018
& $python -m scripts.prepare_byra_closure_cache
$registry = 'experiments/registry.csv'
$template = 'experiments/registry.template.csv'
if (-not (Test-Path $registry)) { Copy-Item $template $registry }
& $python -m pytest -q
$runner = 'scripts\run_plan_closure.py'
$options = @('--model', 'svm_rbf', '--feature', 'lbp', '--execute',
             '--max-seconds', '300', '--max-cache-mib', '64')
& $python $runner @options
```

El verificador comprueba la descarga, las huellas de las particiones y el
preprocesamiento. La prueba opcional de LUS-7Seg se omite en el control de
Byra. El resultado por paciente se resume en
`experiments/results/<ID de ejecucion>/metrics.json`. El AUROC de
referencia es **0,791**. El control ejecuta LBP + SVM, no reentrena las redes.
El registro y la bitacora generados en el clon son locales.

## Evidencia y datos

- `experiments/reports/c06/`: metricas por modelo, contrastes pareados,
  calibracion, curvas resumidas, estabilidad, explicabilidad de las tres
  redes, costo de extraccion y preentrenamiento auxiliar. Las tablas no
  incluyen filas por paciente ni por imagen.
- `configs/byra_plan_closure.yaml`: configuracion, huellas de integridad y
  semilla que fija las particiones. El manifiesto se regenera localmente.
- `SHA256SUMS`: huella de cada archivo del paquete.
- No se incluyen ecografias, predicciones individuales ni pesos.
  Los scripts y las pruebas de otros analisis no implican que esos datos o
  pesos se distribuyan en este paquete.

Citar el [conjunto de Byra](https://zenodo.org/records/1009146),
publicado bajo CC BY 4.0, y su
[articulo](https://doi.org/10.1007/s11548-018-1843-2). El material auxiliar
de [LUS-7Seg](https://doi.org/10.17632/cwc37g672d.1) y
[TCIA B-mode-and-CEUS-Liver](https://doi.org/10.7937/TCIA.2021.v4z7-tc39)
conserva sus condiciones de uso y atribucion. La licencia MIT de este
paquete se aplica al codigo, no sustituye las licencias de los datos.

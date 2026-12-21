# C.A.V.A. Electronic Tongue AI Lab

Autorskie laboratorium dydaktyczne do prowadzenia warsztatu 3 × 45 min: od symulacji ISE przez klasyczne oznaczenia, kampanię, integrację i EDA do regresji, interpretacji oraz testu próbki rzecznej.

## Uruchomienie lokalne

Python 3.11–3.12:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Wdrożenie Streamlit Community Cloud

1. Utwórz repozytorium GitHub (na etapie testów rekomendowane prywatne).
2. Umieść wszystkie pliki projektu w katalogu głównym repozytorium.
3. Na https://share.streamlit.io/ wybierz New app, połącz GitHub i wskaż repozytorium, branch oraz `app.py`.
4. Wybierz Python 3.12, jeśli dostępny. Wdrożenie z repozytorium prywatnego wymaga udzielenia Streamlit odpowiedniego dostępu.
5. Ustal dostęp do wdrożonej aplikacji; nie należy mylić publicznego repozytorium z publiczną aplikacją.

## Moduły

- **Laboratorium:** sześć ISE, pH, przewodność, temperatura, Ag/AgCl, animowane przebiegi pomiaru, zmiana konfiguracji, kalibracyjny i matrycowy efekt interferencji, 60/120/300 s lub automatycznie.
- **Pomiar wstępny:** indywidualne kalibracje i oznaczenia w wodzie oraz próbce rzecznej.
- **Kampania:** niezależne próbki i powtórzenia, zapis odczytów, stabilność, T90.
- **Integracja:** średnie po Sample ID; wykluczenie kalibracji/pomiarów wstępnych z uczenia.
- **EDA:** statystyka opisowa, histogramy, boxploty, violin, scatter, pairplot, korelacje Pearsona/Spearmana, braki i czas pomiaru.
- **Modele AI:** klasyczne regresje, PLS, KNN, drzewa, RF, GB, SVR i MLP. Suwaki hiperparametrów, R², MAE, RMSE, parity, reszty, historia, MDI RF i permutation importance MLP na walidacji.
- **Eksperymenty ML:** krzywe uczenia, ponowny trening po usunięciu cechy, test szumu na walidacji.
- **Blind River Test:** klasyczne ISE vs. ML z ukrytą referencją, szum i dryft.
- W każdym module dostępny jest podgląd kodu Python.

## Metodologia i ograniczenia

Dane są syntetyczne. Zastosowano uproszczone równanie Nikolskiego–Eisenmana dla par tej samej wartościowości (aktywności przybliżone stężeniami). Współczynniki selektywności, dynamika, macierz i sprzężenia są hipotetyczne. EC jest przybliżeniem z jonami bilansującymi ładunek, a pH nie stanowi pełnego modelu specjacji. Sama obecność kolejnej elektrody nie generuje interferencji chemicznej; efekt włączania kanału jest opcjonalnym zakłóceniem elektronicznym. T90 jest przewidywany przez model dynamiki, nie mierzony niezależnie.

Próbki są dzielone po agregacji powtórzeń; skalowanie X i Y dopasowuje się wyłącznie na treningu. Walidacja służy do porównania konfiguracji, a oddzielna próbka syntetyczna do niezależnego testu. Wielokrotne dobieranie parametrów na walidacji może prowadzić do optymalizacji pod ten zbiór. MDI i permutation importance nie dowodzą związku przyczynowego; korelacje cech wpływają na oba wyniki. Ekstrapolacja do prawdziwych próbek wymaga danych eksperymentalnych i walidacji.

Surowe odczyty/zbiór zagregowany, przebiegi i historia modeli są eksportowalne do CSV. Stan jest sesyjny, utrata sesji może skasować dane nieeksportowane. Kod nie zawiera sekretów ani rzeczywistych danych środowiskowych.

Inspiracja naukowa: H. Bekiroğlu Ataş, A. Kenar, M. Taştekin, *Talanta* 217 (2020) 121110, https://doi.org/10.1016/j.talanta.2020.121110; A. Mimendia et al., *Environmental Modelling & Software* 25 (2010), 1023–1030, https://doi.org/10.1016/j.envsoft.2009.12.003.

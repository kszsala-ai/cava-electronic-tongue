# C.A.V.A. Electronic Tongue AI Lab — wersja 0.9 (interfejs oryginalny + Python)

Wersja hybrydowa do wdrożenia w Streamlit Community Cloud. **To nie jest ponowne rysowanie aplikacji przy użyciu widgetów Streamlit.** Interfejs pochodzi bezpośrednio z wersji 0.8 udostępnionej przez ChatGPT Sites: zlewka z elektrodami, animacje, siedem etapów, instrukcje, schematy wszystkich algorytmów, wykresy, kampanie i test rzeczny. Względem źródła zmieniono jedynie uruchamianie treningu, informację o bibliotece, numer wersji oraz warstwę techniczną osadzenia.

## Aktualizacja istniejącej aplikacji — bez zakładania nowego repozytorium lub zmiany linku

1. Rozpakuj ZIP. Otwórz swoje repozytorium `cava-electronic-tongue` na GitHubie.
2. Przed aktualizacją możesz zapisać istniejącą wersję jako brancha kopii zapasowej, np. `backup-v08`. Zachowasz możliwość powrotu.
3. Na gałęzi `main` wybierz **Add file → Upload files**. Przeciągnij **rozpakowaną zawartość** archiwum, w tym cały folder `frontend`. Struktura musi być taka:

```
cava-electronic-tongue/
├── app.py
├── backend.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── engine.js
│   ├── app.js
│   ├── bridge.js
│   └── predict.js
├── test_backend.py
├── test_host.py
└── test_bridge.js
```

Stare `simulator.py`, `modeling.py`, `test_lab.py`, `test_app.py` z wersji 0.8 nie są używane przez nową aplikację. Mogą zostać w repozytorium. Nowe testy uruchamiaj według instrukcji poniżej. Jeśli GitHub nie przyjmie ukrytego folderu `.streamlit`, dodaj plik z nazwą ścieżki `.streamlit/config.toml` przez Add file → Create new file albo zachowaj istniejący config. Nie wgrywaj pliku secrets.toml.

4. **Commit changes** na `main`. Główny plik nadal nazywa się `app.py`. Streamlit powinien automatycznie wykryć zmiany i zainstalować nowe zależności. Jeśli nie, wejdź w Manage app → Reboot app.
5. Ustawienie hasła pozostaje takie samo: na https://share.streamlit.io/ → Settings → Secrets zachowaj wpis:

```toml
APP_PASSWORD = "TWOJE_HASLO"
```

Jeśli wcześniej już wpisałaś APP_PASSWORD, nie zmieniaj go i nie dodawaj ponownie kodu logowania. Nowy app.py zawiera logowanie. Brak lub pusty sekret blokuje aplikację. Ustawienia Sharing działają niezależnie od hasła, a hasło jest jedynie prostą kontrolą dostępu do normalnego interfejsu. Kod frontend jest statyczny; nie przechowuj w nim tajemnic ani danych poufnych. Jeśli potrzebujesz rzeczywistej kontroli tożsamości i dostępu do kodu, wybierz prywatną aplikację i zaproszenia Streamlit. Nie publikuj hasła w GitHubie.

6. Po aktualizacji otwórz ten sam link Streamlit, zaloguj się i sprawdź: Laboratorium → Kampania → Przygotowanie → AI (Ridge) → Test rzeczny. Ewentualnie odśwież raz stronę po zakończeniu wdrożenia. Uwaga: odświeżenie resetuje eksperymenty w bieżącej sesji.

## Jak działa ta wersja?

- HTML/CSS/JavaScript wersji oryginalnej wykonują lokalnie pomiary, animacje, kalibracje, generowanie danych, przygotowanie danych, EDA, wykresy, przełączanie zakładek oraz predykcję zapisanego modelu. Nie dochodzi do ponownego wywołania całej aplikacji Python przy zwykłym kliknięciu w laboratorium.
- Po kliknięciu „Wytrenuj i zapisz model” frontend wysyła tylko syntetyczny zbiór treningowy i konfigurację do backendu Python. Backend wykorzystuje scikit-learn lub natywny XGBoost, wykonuje grupowy podział danych i standaryzację dopasowaną do treningu, zwraca metryki i serializowane parametry modelu (JSON, bez pickle).
- Każdy z sześciu jonów ma osobny model. Ridge, regresja liniowa, KNN, drzewo, Random Forest, XGBoost i MLP wykorzystują te same suwaki i schematy co wersja oryginalna. Ważność RF/XGBoost to ważność oparta na podziałach; MLP – przyrost MAE po permutacji cechy na walidacji.
- Przeglądarka wykorzystuje zapisane parametry do natychmiastowej predykcji nowych próbek. Dzięki temu wybór zapisanych modeli w teście rzecznym nie wymaga kolejnych zapytań do serwera.
- Dane i modele są w pamięci bieżącej sesji. Pobierz wyniki CSV przed odświeżeniem/wyjściem. Każdy student ma oddzielny seed i zestaw danych. Nie jest to wspólna baza.
- Numeryczne wyniki modeli mogą różnić się od wcześniejszej wersji JS. Podglądy kodu w aplikacji mają charakter dydaktycznych odpowiedników, nie są dosłownym wydrukiem całego backendu. Wszystkie dane i parametry elektrod pozostają syntetyczne. To nie jest zwalidowany chemicznie instrument pomiarowy.

## Testy przed warsztatem

Lokalnie wymagana jest wersja Python 3.12 oraz Node.js wyłącznie do testów międzyjęzykowych (Node nie jest potrzebny do wdrożenia na Streamlit). Instalacja:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Do uruchomienia lokalnego utwórz prywatny plik `.streamlit/secrets.toml` z APP_PASSWORD. Pliku nie publikuj. Jeśli platforma lokalna nie posiada koła xgboost-cpu, użyj standardowego xgboost; wariant CPU jest przeznaczony dla hostingu Linux.

```bash
python -m unittest -v test_backend.py test_host.py
node test_bridge.js
```

Testy sprawdzają wszystkie siedem algorytmów i zgodność predykcji JavaScript z predykcją Python, odrzucanie niekompletnych danych, hasło, przekazywanie żądania treningowego i protokół komunikacji komponentu. Testy automatyczne nie zastępują próby wdrożonej strony. Nie przeprowadzono pełnego testu wizualnego osadzenia w przeglądarce ani testu obciążenia 15 równoczesnych osób. W razie problemu z rozmiarem osadzonego okna lub logowaniem prześlij zrzut ekranu i komunikaty Cloud logs. 

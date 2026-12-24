"""
CardioMyoLyser – narzędzie do analizy skurczów kardiomiocytów hiPSC-CMs

Autor: Ihor Mokrytskyi
Opiekun naukowy: dr Michał Sarna
Rok: 2025
Instytucja: Uniwersytet Jagielloński, Wydział Biochemii, Biofizyki i Biotechnologii
Kierunek: Bioinformatyka

Opis:
--------
CardioMyoLyser to interaktywna aplikacja graficzna służąca do analizy sygnałów kurczliwości
komórek mięśnia sercowego pochodzących z ludzkich indukowanych pluripotentnych komórek macierzystych (hiPSC-CMs),
zarejestrowanych za pomocą mikroskopii sił atomowych (AFM).

Główne funkcjonalności:
-------------------------
- Wczytywanie danych z plików tekstowych (.txt) zawierających pomiary czas–ugięcie.
- Wybór trybu analizy: „Deflection” (ugięcie belki) lub „Force” (siła skurczu).
- Wieloetapowa obróbka sygnału: normalizacja, korekcja tła, wykrywanie ekstremów, filtracja (Savitzky–Golay).
- Kalibracja krzywej deflection → force przy użyciu zadanego współczynnika konwersji.
- Automatyczna analiza cykli skurcz–rozkurcz: obliczanie amplitudy, czasu trwania, szybkości narastania i opadania, AUC.
- Generowanie statystyk zbiorczych.
- Eksport wyników do plików CSV i TXT.

Wymagania:
-----------
- Python 3.x
- PyQt5
- NumPy
- SciPy
- peakutils
- Matplotlib

Uwaga dotycząca kalibracji:
----------------------------
Podczas pracy w trybie „Deflection” dane przedstawiają ugięcie belki sondy AFM, które nie jest miarą siły.
Aby uzyskać wartości siły (tryb „Force”), należy przeprowadzić kalibrację, czyli przemnożyć dane przez współczynnik
wynikający ze stałej sprężystości belki i ustawień detektora (zgodnie z prawem Hooke’a: F = k·Δx).
Wartość kalibracji może być różna dla różnych pomiarów, w zależności od użytej sondy i warunków eksperymentalnych.

Licencja:
----------
Oprogramowanie stworzone letna potrzeby pracy licencjackiej. Do użytku akademickiego i badawczego.

---------

How the program works, in short
-------------------------------
MainWindow       one window: load a file, then click ONE button whose text changes after every step:
                 "Normalise to zero" -> "Remove background" -> "Find extrema" -> "Calibrate" -> (Analyse Data)
                 The signal (self.y_data) is changed IN PLACE by each step; there is no undo, only Restart.
AnalysisWindow   one beat = from one minimum to the next minimum, with the maximum in between.
                 Shows a table of 7 metrics per beat, a statistics summary and a plot of one beat at a time.
"""
import sys

from PyQt5.QtWidgets import QApplication

from gui.main_window import MainWindow


if __name__ == "__main__":
    app = QApplication(sys.argv)
    main_window = MainWindow()
    main_window.show()
    sys.exit(app.exec_())        # start Qt's event loop; the program waits for clicks until the window closes

# Betriebshandbuch Datenplattform

Fiktives Unternehmen: Mainblick Analytics GmbH, Frankfurt am Main. Version 2.3.

## 1. Architektur

Die Datenplattform besteht aus einem Data Lake auf Objektspeicher, einem Data Warehouse fuer Berichte und einer Orchestrierung mit Airflow. Rohdaten landen in der Bronze-Schicht, bereinigte Daten in der Silber-Schicht und fachliche Kennzahlen in der Gold-Schicht.

## 2. Ladezeiten und Service-Level

Die naechtlichen Batch-Ladungen starten um 2 Uhr. Alle Gold-Tabellen muessen bis 6 Uhr morgens aktualisiert sein, damit die Berichte zu Arbeitsbeginn verfuegbar sind. Die vereinbarte Verfuegbarkeit des Data Warehouse betraegt 99,5 Prozent pro Monat.

## 3. Rufbereitschaft

Die Rufbereitschaft wechselt woechentlich jeweils montags um 9 Uhr. Die Reaktionszeit fuer Stoerungen mit Prioritaet 1 betraegt 30 Minuten, fuer Prioritaet 2 vier Stunden. Stoerungen werden im Ticketsystem dokumentiert. Nach jedem Vorfall mit Prioritaet 1 wird innerhalb von fuenf Arbeitstagen eine Nachbetrachtung ohne Schuldzuweisung erstellt.

## 4. Datensicherung

Das Data Warehouse wird taeglich gesichert. Die Sicherungen werden 35 Tage aufbewahrt. Monatliche Sicherungen werden zusaetzlich fuer zwoelf Monate archiviert. Eine Wiederherstellung wird einmal pro Quartal getestet.

## 5. Datenqualitaet

Jede Pipeline enthaelt automatische Pruefungen auf Vollstaendigkeit, Eindeutigkeit von Schluesseln und Aktualitaet. Schlaegt eine kritische Pruefung fehl, wird die Ladung der Gold-Schicht angehalten und die Rufbereitschaft benachrichtigt. Weicht die Zeilenanzahl einer Tabelle um mehr als 20 Prozent vom Durchschnitt der letzten sieben Tage ab, wird eine Warnung ausgegeben.

## 6. Aenderungen

Aenderungen am Produktivsystem erfolgen ausschliesslich ueber Pull Requests mit mindestens einem Review. Deployments in die Produktion sind von Montag bis Donnerstag erlaubt; am Freitag gilt ein Deployment-Stopp, ausser bei dringenden Fehlerbehebungen.

## 7. Personenbezogene Daten

Personenbezogene Daten werden in der Silber-Schicht pseudonymisiert. Rohdaten mit personenbezogenen Daten werden nach 90 Tagen geloescht. Zugriff auf nicht pseudonymisierte Daten erhalten nur Personen mit dokumentierter Freigabe.

# Licensing recommendation
* **Code:** MIT (included `LICENSE`) — simple and permissive. Apache-2.0 is a reasonable alternative if you want an explicit patent grant; switch before the first public release if desired.
* **Data:** *not* covered by the code licence. The external datasets keep their original licences/terms (to be confirmed by the project owner); they are git-ignored. Never commit participant data from the MQ study; use pseudonymous codes and keep the key elsewhere.
* **Models:** the breast model is derived from third-party data; confirm that the source licence permits redistribution of derived models before publishing `models/*.joblib`.

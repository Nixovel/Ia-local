# Modèles en ligne (Claude, GPT, Gemini…)

Lumen peut aussi se servir de modèles **en ligne**, avec **votre propre clé d'API**, à côté de vos modèles locaux :
Claude (Anthropic), GPT (OpenAI), Gemini (Google), Mistral, DeepSeek, Grok (xAI), Groq, OpenRouter, ou toute API au
format d'OpenAI (« chat completions »).

> **Avec ces modèles, rien n'est plus local.** Vos messages, images et résultats d'outils partent chez le fournisseur
> choisi, qui les traite selon ses conditions et les facture à son tarif. L'interface le rappelle dès qu'un de ces modèles
> est choisi (« En ligne · … » en haut, et sous la zone de saisie). Les modèles locaux, eux, restent 100 % hors ligne.

## Ajouter une clé

1. Réglages → **Modèles en ligne (API)** → « Ajouter une clé » à côté du fournisseur.
2. Collez la clé, puis « Enregistrer ». Lumen l'essaie aussitôt (il demande la liste des modèles) : une clé refusée n'est
   pas gardée, et le message dit pourquoi.
3. Les modèles du fournisseur apparaissent dans le sélecteur, groupe **« En ligne »**.

Où trouver une clé : console.anthropic.com, platform.openai.com, aistudio.google.com, console.mistral.ai,
platform.deepseek.com, console.x.ai, console.groq.com, openrouter.ai (une seule clé pour des centaines de modèles).
« Autre fournisseur » : son adresse (`https://…/v1`), un identifiant court et la clé.

## Ce qui marche

- discussion en direct, images, mode Agent / Web / Labo (les **outils restent ceux de cet ordinateur**, et chaque action
  demande toujours votre accord : le fournisseur ne fait que proposer les actions) ;
- la réflexion de Claude, affichée en résumé quand vous la demandez (Claude récents : réflexion adaptative et niveau
  d'effort ; anciens Claude : budget de réflexion) ;
- arrêter une réponse coupe aussi la requête chez le fournisseur.

Jamais de préchauffage ni de « préparation à l'ouverture » avec un modèle en ligne : ils seraient facturés.

## Les clés

Gardées sur cet ordinateur seulement, dans `~/.lumen/api-en-ligne/fournisseurs.json` (droits 600). Lumen ne les
réaffiche jamais (seulement « …abcd »), ne les écrit dans aucun journal ni message d'erreur, et seule la page de Lumen sur
cet ordinateur peut s'en servir (une autre page web ne peut ni les lire ni lancer une requête payante). « Retirer »
oublie la clé ; « Désactiver » cache les modèles sans l'oublier.

Code : `agent/api-en-ligne.ts` (relais, traduction vers l'API Messages d'Anthropic et vers celle d'OpenAI),
`src/components/ApiEnLigne.tsx` (Réglages). Banc d'essai, avec de faux fournisseurs et sans clé :
`node --import ./scripts/ts-ext.mjs scripts/banc-api-en-ligne.ts`.

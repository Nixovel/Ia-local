// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Page « Mémoire » : ce que Lumen sait de l'utilisateur (lib/memoire.ts). Voir, chercher, ajouter, modifier, épingler,
 * supprimer chaque souvenir, tout effacer, exporter en JSON ; interrupteurs « Mémoire activée » et « Partager avec les
 * modèles en ligne » ; taille du bloc envoyé au modèle et aperçu exact de ce qu'il reçoit.
 */
import { useMemo, useState } from 'react'
import { BookUser, Check, ChevronDown, Download, Eye, PanelLeft, Pencil, Pin, PinOff, Plus, Search, Trash, TriangleExclamationPoint, X } from 'lucide-react'
import { toast, useStore } from '../store'
import { apercuMemoire, memoirePour } from '../chat'
import { dossierDonnees } from '../lib/sauvegarde'
import { downloadText } from '../lib/files'
import { isApiModel } from '../lib/ollama'
import {
  CATEGORIES, creerSouvenir, devinerCategorie, donneeSensible, doublon, exportMemoire, LIBELLE_CATEGORIE, MAX_CARACTERES_SOUVENIR, MAX_JETONS_MEMOIRE,
  nettoyerTexte, ordreAffichage, type Categorie, type Souvenir,
} from '../lib/memoire'
import { Button, IconButton, Meter, useArmed } from '../components/ui'
import '../components/Memoire.css'

/** « aujourd'hui », « hier », « le 28 nov. » */
function quand(ts: number): string {
  const d = new Date(ts)
  const today = new Date()
  today.setHours(0, 0, 0, 0)
  const diff = Math.round((today.getTime() - new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()) / 86_400_000)
  if (diff <= 0) return "aujourd'hui"
  if (diff === 1) return 'hier'
  return `le ${d.toLocaleDateString('fr-FR', { day: 'numeric', month: 'short', ...(d.getFullYear() !== today.getFullYear() ? { year: 'numeric' } : {}) })}`
}

const pluriel = (n: number, mot: string) => `${n} ${mot}${n > 1 ? 's' : ''}`
const sansAccents = (t: string) => t.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase()

export function MemoireView() {
  const souvenirs = useStore((s) => s.souvenirs)
  const active = useStore((s) => s.memoireActive)
  const enLigne = useStore((s) => s.memoireEnLigne)
  const sidebarOpen = useStore((s) => s.sidebarOpen)
  const selected = useStore((s) => s.selectedModel)
  const models = useStore((s) => s.runtime.models)
  const [q, setQ] = useState('')
  const [filtre, setFiltre] = useState<Categorie | null>(null)
  const [voir, setVoir] = useState(false)
  const [armed, trigger] = useArmed()

  const liste = useMemo(() => Object.values(souvenirs).sort(ordreAffichage), [souvenirs])
  // Ce que recevrait maintenant une nouvelle conversation avec le modèle choisi (mêmes règles que chat.ts)
  const bloc = useMemo(() => apercuMemoire(selected), [souvenirs, selected, models, active, enLigne])
  const exclus = useMemo(() => new Set(bloc.exclus.map((s) => s.id)), [bloc])
  const politique = memoirePour(selected, models.find((m) => m.name === selected))

  const query = sansAccents(q.trim())
  const visibles = liste.filter((s) => (!filtre || s.categorie === filtre) && (!query || sansAccents(s.texte).includes(query) || sansAccents(s.source?.titre ?? '').includes(query)))
  const parCategorie = CATEGORIES.map((c) => [c, visibles.filter((s) => s.categorie === c)] as const).filter(([, l]) => l.length)
  const compte = (c: Categorie) => liste.filter((s) => s.categorie === c).length

  const exporter = () =>
    downloadText(exportMemoire(liste), `lumen-memoire-${new Date().toISOString().slice(0, 10)}.json`, 'application/json')

  return (
    <div className="page">
      <div className="page-main">
        <div className="page-head">
          {!sidebarOpen && <IconButton icon={PanelLeft} label="Afficher la barre latérale" onClick={() => useStore.getState().toggleSidebar()} />}
          <div className="page-head-text">
            <h1 className="h1">Mémoire</h1>
            <span className="secondary">
              {liste.length ? pluriel(liste.length, 'souvenir') : 'Aucun souvenir'} · gardés sur cet ordinateur ({dossierDonnees || '~/.lumen/donnees'}), jamais envoyés sur
              Internet{enLigne ? ', sauf aux modèles en ligne (vous l’avez autorisé)' : ''}
            </span>
          </div>
          <div className="input-icon">
            <Search size={14} className="muted" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Rechercher un souvenir…" aria-label="Rechercher un souvenir" />
          </div>
          <Button icon={Download} disabled={!liste.length} onClick={exporter}>
            Exporter (.json)
          </Button>
          <Button
            variant="danger"
            icon={Trash}
            disabled={!liste.length}
            onClick={() => {
              if (trigger()) {
                useStore.getState().effacerMemoire()
                toast('Mémoire effacée (gardée 30 jours dans la corbeille du dossier de données)', 'success')
              }
            }}
          >
            {armed ? 'Confirmer : tout effacer' : 'Tout effacer'}
          </Button>
        </div>

        <div className="souv-page lib-section">
          <section className="souv-bloc">
            <button type="button" className="toggle-row" onClick={() => useStore.getState().setMemoireActive(!active)} aria-pressed={active}>
              <span className="toggle-text">
                <span className="label-sm">Mémoire activée</span>
                <span className="caption muted">
                  {active
                    ? 'Dans toutes les conversations, l’IA retient ce que vous lui apprenez d’utile sur vous (prénom, matériel, préférences, projets) et s’en sert ensuite. Elle vous le montre à chaque fois (« Retenu », avec Annuler).'
                    : 'Désactivée : rien n’est envoyé au modèle et il ne peut rien retenir. Vos souvenirs restent ici.'}
                </span>
              </span>
              <span className={`switch${active ? ' is-on' : ''}`}>
                <i />
              </span>
            </button>
            <button type="button" className="toggle-row" onClick={() => useStore.getState().setMemoireEnLigne(!enLigne)} aria-pressed={enLigne} disabled={!active}>
              <span className="toggle-text">
                <span className="label-sm">Partager la mémoire avec les modèles en ligne</span>
                <span className="caption muted">
                  {enLigne
                    ? 'Activé : les modèles en ligne (Claude, GPT… avec votre clé d’API) reçoivent vos souvenirs avec chaque message, chez leur fournisseur, et peuvent en ajouter.'
                    : 'Désactivé (par défaut) : les modèles en ligne ne voient pas votre mémoire et ne peuvent pas y écrire. Les modèles de cet ordinateur et de votre PC jumelé, si.'}
                </span>
              </span>
              <span className={`switch${enLigne && active ? ' is-on' : ''}`}>
                <i />
              </span>
            </button>
          </section>

          <Ajout souvenirs={liste} />

          <section className="souv-bloc">
            <div className="souv-budget">
              <span className="label-sm">Envoyé au modèle</span>
              <span className="caption muted">
                {!politique.bloc
                  ? active && isApiModel(selected)
                    ? 'rien : le modèle choisi est en ligne et le partage est coupé'
                    : 'rien : mémoire désactivée'
                  : `≈ ${Math.round(bloc.jetons)} / ${MAX_JETONS_MEMOIRE} jetons · ${pluriel(bloc.inclus.length, 'souvenir')}`}
              </span>
              <Meter value={politique.bloc ? Math.min(1, bloc.jetons / MAX_JETONS_MEMOIRE) : 0} />
              <Button small variant="ghost" icon={voir ? ChevronDown : Eye} onClick={() => setVoir((v) => !v)} aria-expanded={voir}>
                {voir ? 'Masquer' : 'Voir ce qu’il reçoit'}
              </Button>
            </div>
            {bloc.exclus.length > 0 && (
              <p className="caption souv-alerte">
                <TriangleExclamationPoint size={14} />
                <span>
                  La mémoire dépasse sa taille maximale (≈ {MAX_JETONS_MEMOIRE} jetons) : {pluriel(bloc.exclus.length, 'souvenir')} parmi les moins
                  importants {bloc.exclus.length > 1 ? 'ne sont' : 'n’est'} pas {bloc.exclus.length > 1 ? 'envoyés' : 'envoyé'} au modèle (marqués « non envoyé »).
                  Épinglez ceux qui comptent, ou supprimez ceux qui ne servent plus.
                </span>
              </p>
            )}
            {voir && (
              <>
                <p className="caption muted">
                  Ajouté aux consignes de chaque nouvelle conversation, toujours au même endroit et dans le même ordre : le moteur garde ce début
                  de prompt en cache tant que la mémoire ne change pas. Un souvenir appris dans une conversation n’est pas rajouté à celle-ci
                  (elle le contient déjà).
                </p>
                <pre className="souv-apercu">{politique.bloc ? bloc.texte : '(rien : la mémoire n’est pas envoyée à ce modèle)'}</pre>
              </>
            )}
          </section>

          {liste.length > 0 && (
            <div className="souv-cats" role="tablist" aria-label="Catégories">
              <button type="button" className={`souv-chip${filtre === null ? ' is-on' : ''}`} onClick={() => setFiltre(null)}>
                Tout<small>{liste.length}</small>
              </button>
              {CATEGORIES.filter((c) => compte(c)).map((c) => (
                <button type="button" key={c} className={`souv-chip${filtre === c ? ' is-on' : ''}`} onClick={() => setFiltre(filtre === c ? null : c)}>
                  {LIBELLE_CATEGORIE[c]}
                  <small>{compte(c)}</small>
                </button>
              ))}
            </div>
          )}

          {liste.length === 0 ? (
            <div className="souv-vide">
              <BookUser size={28} strokeWidth={1.4} className="muted" />
              <span className="label">Lumen ne sait encore rien de vous</span>
              <p className="caption muted">
                Parlez-lui normalement : quand vous lui apprenez quelque chose d’utile (« je m’appelle… », « mon PC a une RTX 5080 », « réponds-moi
                en français »), il le retient et vous le montre. Vous pouvez aussi écrire « /retiens … » dans la zone de saisie, ou l’ajouter ci-dessus.
              </p>
            </div>
          ) : visibles.length === 0 ? (
            <p className="caption muted">Aucun souvenir ne correspond.</p>
          ) : (
            parCategorie.map(([c, l]) => (
              <section key={c} className="souv-groupe">
                <span className="overline">{LIBELLE_CATEGORIE[c]}</span>
                <div className="souv-liste">
                  {l.map((s) => (
                    <Ligne key={s.id} s={s} exclu={politique.bloc && exclus.has(s.id)} />
                  ))}
                </div>
              </section>
            ))
          )}
        </div>
      </div>
    </div>
  )
}

/** Choix de la catégorie (« Auto » : devinée d'après le texte). */
function ChoixCategorie({ value, onChange, auto }: { value: Categorie | null; onChange: (c: Categorie | null) => void; auto?: boolean }) {
  return (
    <div className="souv-cats">
      {auto && (
        <button type="button" className={`souv-chip${value === null ? ' is-on' : ''}`} onClick={() => onChange(null)}>
          Auto
        </button>
      )}
      {CATEGORIES.map((c) => (
        <button type="button" key={c} className={`souv-chip${value === c ? ' is-on' : ''}`} onClick={() => onChange(c)}>
          {LIBELLE_CATEGORIE[c]}
        </button>
      ))}
    </div>
  )
}

function Ajout({ souvenirs }: { souvenirs: Souvenir[] }) {
  const [texte, setTexte] = useState('')
  const [categorie, setCategorie] = useState<Categorie | null>(null)
  const propre = nettoyerTexte(texte)
  const ajouter = () => {
    if (!propre) return
    const deja = doublon(propre, souvenirs)
    if (deja) return toast(`Déjà dans la mémoire : ${deja.texte}`)
    const s = creerSouvenir(propre, categorie ?? devinerCategorie(propre), souvenirs, { auteur: 'utilisateur' })
    useStore.getState().ajouterSouvenir(s)
    const sensible = donneeSensible(propre)
    toast(`Retenu : ${s.texte}${sensible ? ` (${sensible} : gardé sur cet ordinateur)` : ''}`, 'success')
    setTexte('')
    setCategorie(null)
  }
  return (
    <section className="souv-bloc">
      <div className="souv-ajout">
        <input
          className="input"
          value={texte}
          maxLength={MAX_CARACTERES_SOUVENIR}
          placeholder="Apprenez-lui quelque chose : « Je préfère des réponses courtes », « Mon PC : RTX 5080, 32 Go »…"
          aria-label="Nouveau souvenir"
          onChange={(e) => setTexte(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && ajouter()}
        />
        <Button variant="primary" icon={Plus} disabled={!propre} onClick={ajouter}>
          Retenir
        </Button>
      </div>
      <div className="souv-cats">
        <span className="caption muted">Catégorie :</span>
        <ChoixCategorie value={categorie} onChange={setCategorie} auto />
        {propre && categorie === null && <span className="caption muted">→ {LIBELLE_CATEGORIE[devinerCategorie(propre)]}</span>}
      </div>
    </section>
  )
}

function Ligne({ s, exclu }: { s: Souvenir; exclu: boolean }) {
  const conversation = useStore((st) => (s.source ? st.conversations[s.source.conversationId] : undefined))
  const [edition, setEdition] = useState(false)
  const [texte, setTexte] = useState(s.texte)
  const [categorie, setCategorie] = useState<Categorie>(s.categorie)
  const [armed, trigger] = useArmed()

  const enregistrer = () => {
    const propre = nettoyerTexte(texte)
    if (!propre) return
    if (propre !== s.texte || categorie !== s.categorie)
      // Modifié par l'utilisateur : la nouvelle version va dans toutes les conversations (plus d'« écrit dans »)
      useStore.getState().remplacerSouvenir({ ...s, texte: propre, categorie, updatedAt: Date.now(), ecritDans: undefined })
    setEdition(false)
  }
  const ouvrirSource = () => {
    if (!conversation) return
    const st = useStore.getState()
    st.openConversation(conversation.id)
    // La carte « Retenu » de ce souvenir, une fois la conversation affichée
    setTimeout(() => {
      const carte = [...document.querySelectorAll<HTMLElement>('.souv-carte')].find((el) => el.textContent?.includes(s.texte))
      carte?.scrollIntoView({ block: 'center', behavior: 'smooth' })
    }, 250)
  }

  return (
    <div className={`souv-item${exclu ? ' is-exclu' : ''}`}>
      <span className="souv-ref" title="Numéro que voit le modèle (pour oublier ou corriger ce souvenir)">{s.ref}</span>
      <div className="souv-corps">
        {edition ? (
          <div className="souv-edition">
            <input
              className="input"
              value={texte}
              maxLength={MAX_CARACTERES_SOUVENIR}
              autoFocus
              aria-label="Texte du souvenir"
              onChange={(e) => setTexte(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') enregistrer()
                if (e.key === 'Escape') setEdition(false)
              }}
            />
            <div className="souv-cats">
              <ChoixCategorie value={categorie} onChange={(c) => c && setCategorie(c)} />
              <span className="spacer" />
              <Button small variant="ghost" icon={X} onClick={() => setEdition(false)}>
                Annuler
              </Button>
              <Button small variant="primary" icon={Check} onClick={enregistrer}>
                Enregistrer
              </Button>
            </div>
          </div>
        ) : (
          <span className="souv-texte">{s.texte}</span>
        )}
        <span className="souv-meta">
          <span>{s.auteur === 'ia' ? 'Appris par l’IA' : 'Ajouté par vous'}</span>
          {s.source &&
            (conversation ? (
              <button type="button" onClick={ouvrirSource} title="Ouvrir la conversation où il a été appris">
                « {conversation.title} »
              </button>
            ) : (
              <span>« {s.source.titre ?? 'conversation supprimée'} »</span>
            ))}
          <span>{quand(s.createdAt)}</span>
          {s.updatedAt !== s.createdAt && <span>modifié {quand(s.updatedAt)}</span>}
          {s.epingle && <span className="accent">Épinglé</span>}
          {exclu && <span className="accent">Non envoyé (mémoire pleine)</span>}
        </span>
      </div>
      {!edition && (
        <div className="souv-actions">
          <IconButton
            icon={s.epingle ? PinOff : Pin}
            label={s.epingle ? 'Ne plus épingler' : 'Épingler : toujours envoyé, même quand la mémoire est pleine'}
            size={14}
            active={s.epingle}
            onClick={() => useStore.getState().remplacerSouvenir({ ...s, epingle: !s.epingle || undefined, updatedAt: Date.now() })}
          />
          <IconButton
            icon={Pencil}
            label="Modifier"
            size={14}
            onClick={() => {
              setTexte(s.texte)
              setCategorie(s.categorie)
              setEdition(true)
            }}
          />
          <IconButton
            icon={Trash}
            label={armed ? 'Cliquer encore pour supprimer' : 'Supprimer ce souvenir'}
            size={14}
            active={armed}
            className={armed ? 'danger' : ''}
            onClick={() => {
              if (trigger()) {
                useStore.getState().supprimerSouvenir(s.id)
                toast(`Oublié : ${s.texte}`, 'success')
              }
            }}
          />
        </div>
      )}
    </div>
  )
}

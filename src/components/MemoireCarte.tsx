// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Carte d'un outil de mémoire dans la conversation (remember, forget, update_memory) : discrète, une ligne,
 * « Retenu : … » avec un bouton Annuler (puis Rétablir). L'annulation est signalée au modèle avec le message suivant de
 * l'utilisateur (chat.ts, noteMemoirePendante), sans réécrire l'historique déjà envoyé.
 */
import { BookmarkCheck, BookmarkPlus, BookmarkX, BookUser, LoaderCircle, Redo2, ShieldAlert, Undo2, type LucideIcon } from 'lucide-react'
import { depotMemoire, useStore, type ToolCall } from '../store'
import { HELD_TOOL } from '../chat'
import { annulerEffet, LIBELLE_CATEGORIE, raisonRefus, retablirEffet, type EffetMemoire } from '../lib/memoire'
import { Button, IconButton } from './ui'
import './Memoire.css'

const ACTION: Record<EffetMemoire['action'], { label: string; annule: string; icon: LucideIcon }> = {
  ajout: { label: 'Retenu', annule: 'Pas retenu (annulé)', icon: BookmarkPlus },
  oubli: { label: 'Oublié', annule: 'Oubli annulé', icon: BookmarkX },
  modif: { label: 'Mémoire corrigée', annule: 'Correction annulée', icon: BookmarkCheck },
}

const texteDemande = (call: ToolCall) => String(call.args.fact ?? call.args.match ?? (call.args.ref ? `[${String(call.args.ref)}]` : ''))

export function CarteMemoire({ call, msgId }: { call: ToolCall; msgId: string }) {
  const convId = useStore((s) => s.activeId)
  const e = call.memoire
  const ouvrirMemoire = () => useStore.getState().setView('memoire')

  const basculer = () => {
    if (!e || !convId) return
    const suivant = e.annule ? retablirEffet(e, depotMemoire()) : annulerEffet(e, depotMemoire())
    useStore.getState().patchToolCall(convId, msgId, call.id, { memoire: suivant })
  }

  // En cours (l'outil s'exécute en un instant : rarement visible)
  if (call.status === 'pending' || call.status === 'running')
    return (
      <div id={`outil-${call.id}`} className="souv-carte is-neutre">
        <span className="souv-carte-icone">
          <LoaderCircle size={13} />
        </span>
        <span className="souv-carte-label">Mémoire…</span>
        <span className="souv-carte-texte">{texteDemande(call)}</span>
      </div>
    )

  // Refus (donnée sensible, souvenir introuvable, mémoire désactivée) ou mis de côté. Une donnée sensible n'est pas réaffichée.
  if (call.status !== 'done' || (!e && call.status === 'done' && !/^(Déjà retenu|Rien à changer)/.test(call.output ?? ''))) {
    const sensible = raisonRefus(call.output ?? '')
    const detail =
      call.output === HELD_TOOL
        ? 'le modèle devait d’abord vous répondre'
        : sensible
          ? `donnée sensible (${sensible}) : rien n’a été gardé`
          : (call.output ?? '').replace(/^Pas retenu : /, '').split(/(?<=\.) /)[0]
    return (
      <div id={`outil-${call.id}`} className={`souv-carte ${call.status === 'done' ? 'is-neutre' : 'is-refus'}`}>
        <span className="souv-carte-icone">
          <ShieldAlert size={13} strokeWidth={1.8} />
        </span>
        <span className="souv-carte-label">{call.output === HELD_TOOL ? 'Mis de côté' : call.name === 'remember' ? 'Pas retenu' : 'Mémoire inchangée'}</span>
        <span className="souv-carte-texte">{detail}</span>
      </div>
    )
  }

  // Déjà là, rien à changer
  if (!e)
    return (
      <div id={`outil-${call.id}`} className="souv-carte is-neutre">
        <span className="souv-carte-icone">
          <BookUser size={13} strokeWidth={1.8} />
        </span>
        <span className="souv-carte-label">Déjà en mémoire</span>
        <span className="souv-carte-texte">{call.output?.replace(/^(Déjà retenu|Rien à changer :) /, '')}</span>
        <IconButton icon={BookUser} label="Ouvrir la mémoire" size={14} onClick={ouvrirMemoire} />
      </div>
    )

  const a = ACTION[e.action]
  const texte = e.action === 'modif' && e.avant ? `${e.avant.texte} → ${e.souvenir.texte}` : e.souvenir.texte
  return (
    <div id={`outil-${call.id}`} className={`souv-carte${e.annule ? ' is-annule' : ''}`} role="status">
      <span className="souv-carte-icone">
        <a.icon size={13} strokeWidth={1.8} />
      </span>
      <span className="souv-carte-label">{e.annule ? a.annule : `${a.label} :`}</span>
      <span className="souv-carte-texte" title={texte}>
        {texte}
      </span>
      <span className="souv-carte-cat">{LIBELLE_CATEGORIE[e.souvenir.categorie]}</span>
      <Button
        small
        variant="ghost"
        icon={e.annule ? Redo2 : Undo2}
        onClick={basculer}
        title={e.annule ? 'Refaire ce changement de la mémoire' : e.action === 'ajout' ? 'Retirer ce souvenir de la mémoire' : 'Défaire ce changement de la mémoire'}
      >
        {e.annule ? 'Rétablir' : 'Annuler'}
      </Button>
      <IconButton icon={BookUser} label="Ouvrir la mémoire" size={14} onClick={ouvrirMemoire} />
    </div>
  )
}

/**
 * The light table's global keyboard shortcuts, one window listener for the whole app. The key
 * map mirrors `SHORTCUT_GROUPS` in ShortcutsModal. Browser shortcuts (Ctrl / Cmd / Alt) pass
 * through untouched, and nothing but Escape is taken from a text control, so typing in the
 * search or scan boxes never marks a photo. A slider keeps only the keys that move it: after a
 * drag in the HDR Studio the focus is still on the slider, and H, \ and Escape must go on working.
 */
import { useEffect, useLayoutEffect, useRef, type RefObject } from "react";

import { useDarkroom, type DarkroomStore } from "../state/useDarkroomStore";

export interface UseHotkeysOptions {
  /** The semantic search box the `/` key focuses. */
  searchInputRef: RefObject<HTMLInputElement | null>;
}

const TEXT_CONTROLS: ReadonlySet<string> = new Set(["INPUT", "TEXTAREA", "SELECT"]);

export function isTextControl(target: EventTarget | null): target is HTMLElement {
  if (!(target instanceof HTMLElement)) return false;
  return TEXT_CONTROLS.has(target.tagName) || target.isContentEditable;
}

/** The keys a focused slider keeps: the ones that move it, and Tab to leave it. */
const RANGE_KEYS: ReadonlySet<string> = new Set([
  "ArrowLeft",
  "ArrowRight",
  "ArrowUp",
  "ArrowDown",
  "Home",
  "End",
  "PageUp",
  "PageDown",
  "Tab",
]);

function isRangeInput(target: EventTarget | null): target is HTMLInputElement {
  return target instanceof HTMLInputElement && target.type === "range";
}

/** Escape peels one layer: modal, drawers, HDR Studio, 1:1 zoom, loupe / compare, then the search. */
function handleEscape(s: DarkroomStore): boolean {
  if (s.shortcutsModalOpen) s.setShortcutsModalOpen(false);
  else if (s.jobsDrawerOpen) s.setJobsDrawerOpen(false);
  else if (s.cleanupDrawerOpen) s.setCleanupDrawerOpen(false);
  else if (s.hdrStudioOpen) s.setHdrStudioOpen(false);
  else if (s.viewMode === "loupe" && s.loupeZoom1to1) s.setLoupeZoom1to1(false);
  else if (s.viewMode !== "grid") s.setViewMode("grid");
  else if (s.searchResults !== null) s.clearSearch();
  else return false;
  return true;
}

/** The stage shortcuts; returns false for a key it does not own. */
function handleStageKey(s: DarkroomStore, e: KeyboardEvent, searchInput: HTMLInputElement | null): boolean {
  const photo = s.activePhoto;
  switch (e.key) {
    case "/":
      if (!searchInput) return false;
      searchInput.focus();
      searchInput.select();
      return true;
    case "Tab":
      s.toggleZenMode();
      return true;
    case "Enter": {
      const tag = e.target instanceof HTMLElement ? e.target.tagName : "";
      // a focused button or link keeps its own activation
      if (tag === "BUTTON" || tag === "A") return false;
      if (s.viewMode !== "grid" || !photo) return false;
      s.setViewMode("loupe");
      return true;
    }
    case "ArrowRight":
    case "ArrowDown":
      s.stepPhoto(1);
      return true;
    case "ArrowLeft":
    case "ArrowUp":
      s.stepPhoto(-1);
      return true;
    case "0":
    case "1":
    case "2":
    case "3":
    case "4":
    case "5":
      if (photo) void s.markPhoto(photo.id, { user_stars: Number(e.key) });
      return true;
    case "\\":
      if (!s.hdrStudioOpen) return false;
      s.toggleHdrSplitCompare();
      return true;
  }

  switch (e.key.toLowerCase()) {
    case "g":
      s.setViewMode("grid");
      return true;
    case "l":
      s.setViewMode("loupe");
      return true;
    case "c":
      s.setViewMode("compare");
      return true;
    case "p":
      if (photo) void s.markPhoto(photo.id, { user_pick: 1 });
      return true;
    case "x":
      if (photo) void s.markPhoto(photo.id, { user_pick: -1 });
      return true;
    case "u":
      if (photo) void s.markPhoto(photo.id, { user_pick: 0 });
      return true;
    case "a":
      if (photo) void s.acceptSuggestion(photo.id);
      return true;
    case "n":
      s.jumpNextActionable();
      return true;
    case "z":
      // the HDR Studio renders the whole frame: there is no 1:1 crop to switch to
      if (s.hdrStudioOpen) return true;
      if (s.viewMode === "grid" && photo) {
        s.setLoupeZoom1to1(true);
        s.setViewMode("loupe");
      } else {
        s.toggleLoupeZoom();
      }
      return true;
    case "e":
      s.togglePeaking();
      return true;
    case "k":
      if (photo?.scene_id) void s.setSceneCategory(photo.id);
      return true;
    case "h":
      if (photo) s.toggleHdrStudio();
      return true;
  }
  return false;
}

export function useHotkeys({ searchInputRef }: UseHotkeysOptions): void {
  const store = useDarkroom();
  // the listener reads the store as of the key press without re-subscribing on every render
  const storeRef = useRef(store);
  useLayoutEffect(() => {
    storeRef.current = store;
  });

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
      const s = storeRef.current;

      if (isRangeInput(e.target)) {
        if (RANGE_KEYS.has(e.key)) return;
        if (e.key === "Escape") e.target.blur();
      } else if (isTextControl(e.target)) {
        if (e.key === "Escape") e.target.blur();
        return;
      }

      if (e.key === "Escape") {
        if (handleEscape(s)) e.preventDefault();
        return;
      }
      if (e.key === "?") {
        e.preventDefault();
        s.setShortcutsModalOpen(!s.shortcutsModalOpen);
        return;
      }
      // a drawer or modal owns the keyboard; Tab and Enter work inside it as usual
      if (s.shortcutsModalOpen || s.jobsDrawerOpen || s.cleanupDrawerOpen) return;

      if (handleStageKey(s, e, searchInputRef.current)) e.preventDefault();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [searchInputRef]);
}

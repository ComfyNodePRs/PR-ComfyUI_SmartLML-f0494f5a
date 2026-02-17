/** Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Performance utilities for SmartLML nodes with dynamic widget visibility
 * Provides debouncing and widget management
 *
 * NOTE: No onDrawForeground hooks or visibility checks.
 * All nodes configure at load time (setTimeout + onConfigure), regardless of
 * whether they are in the viewport. setDirtyCanvas just sets a boolean flag
 * that ComfyUI's render loop picks up - no batching needed on our side.
 */

// Debounce - limits how often a function can fire
export function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        clearTimeout(timeout);
        timeout = setTimeout(() => func(...args), wait);
    };
}

// Thin wrapper around setDirtyCanvas for API compatibility
// setDirtyCanvas just sets a boolean flag - ComfyUI batches the actual redraws
export const canvasDirtyBatcher = {
    markDirty(node, foreground = true, background = false) {
        if (node?.setDirtyCanvas) {
            node.setDirtyCanvas(foreground, background);
        }
    }
};

// Notify Vue renderer that widget properties changed.
// node.widgets is a shallowReactive array in the Vue frontend - property changes
// on individual widget objects (.hidden, .options.hidden) are NOT tracked.
// A pop+push triggers array reactivity so computed properties (safeWidgets,
// processedWidgets) re-evaluate and pick up the new hidden flags.
export function notifyVue(node) {
    const w = node.widgets;
    if (w?.length) { const t = w.pop(); w.push(t); }
}

// Widget visibility manager - caches state to avoid redundant show/hide cycles
// Uses name→widget Map for O(1) lookups instead of O(n) .find() per call.
// Frontend's isWidgetVisible() checks widget.hidden (LiteGraph canvas) and
// widget.options.hidden (Vue renderer) - no type changes needed.
export function createWidgetVisibilityManager(node) {
    const cache = new Map();
    let widgetMap = null;
    let _vueFlushPending = false;

    // Build/rebuild name→widget Map lazily (invalidated on widget count change)
    function getWidget(name) {
        if (!widgetMap || widgetMap.size !== (node.widgets?.length || 0)) {
            widgetMap = new Map();
            for (const w of node.widgets || []) widgetMap.set(w.name, w);
        }
        return widgetMap.get(name);
    }

    // Auto-batch Vue notification: multiple setVisible() calls in same tick
    // produce a single notifyVue at end of microtask queue
    function scheduleVueFlush() {
        if (_vueFlushPending) return;
        _vueFlushPending = true;
        queueMicrotask(() => {
            _vueFlushPending = false;
            notifyVue(node);
        });
    }

    return {
        setVisible(widgetName, visible) {
            if (cache.get(widgetName) === visible) return;
            const widget = getWidget(widgetName);
            if (!widget) return;
            cache.set(widgetName, visible);
            widget.hidden = !visible;
            if (widget.options) widget.options.hidden = !visible;
            scheduleVueFlush();
        },

        getValue(name) {
            const widget = getWidget(name);
            return widget ? widget.value : null;
        },

        clearCache() {
            cache.clear();
            widgetMap = null;
        }
    };
}

export default {
    debounce,
    canvasDirtyBatcher,
    notifyVue,
    createWidgetVisibilityManager
};

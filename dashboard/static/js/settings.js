// dashboard/static/js/settings.js

document.addEventListener('DOMContentLoaded', () => {
    const settingsManager = new SettingsManager();
    window.settingsManager = settingsManager;
});

class SettingsManager {
    constructor() {
        this.settings = {};
        this.initialSettings = {};
        this.bindEvents();
        this.loadSettings();
    }

    bindEvents() {
        // Tab switching
        document.querySelectorAll('.category-tab').forEach(tab => {
            tab.addEventListener('click', (e) => this.switchTab(e));
        });

        // Save button
        const saveButton = document.getElementById('saveAllSettings');
        if (saveButton) {
            saveButton.addEventListener('click', () => this.saveAllSettings());
        }
    }

    switchTab(event) {
        event.preventDefault();
        const clickedTab = event.currentTarget;
        const category = clickedTab.dataset.category;

        document.querySelectorAll('.category-tab').forEach(tab => tab.classList.remove('active'));
        document.querySelectorAll('.settings-section').forEach(section => {
            section.style.display = 'none';
        });

        clickedTab.classList.add('active');
        const sectionId = `${category}-settings`;
        const section = document.getElementById(sectionId);
        if (section) {
            section.style.display = 'block';
        }

        // Hide/show save buttons based on tab (guide is read-only docs)
        const pageActions = document.querySelector('.page-actions');
        if (pageActions) {
            if (category === 'guide') {
                pageActions.style.display = 'none';
            } else {
                pageActions.style.display = 'flex';
            }
        }
    }

    async loadSettings() {
        try {
            const response = await apiGet('/api/settings/all');
            if (response.success && response.data) {
                this.settings = response.data;
                this.initialSettings = JSON.parse(JSON.stringify(response.data)); // Deep copy
                this.renderAllForms(this.settings);
                // Activate the first tab by default
                document.querySelector('.category-tab').click();
            } else {
                showToast('error', response.error || 'Failed to load settings.');
            }
        } catch (error) {
            showToast('error', `Error loading settings: ${error.message}`);
        }
    }

    renderAllForms(data) {
        for (const category in data) {
            const container = document.getElementById(`${category}-settings-form`);
            if (container) {
                container.innerHTML = ''; // Clear previous content
                const formContent = this.renderFormCategory(category, data[category]);
                container.appendChild(formContent);
            }
        }
    }

    renderFormCategory(category, categoryData) {
        const fragment = document.createDocumentFragment();
        for (const key in categoryData) {
            const setting = categoryData[key];
            const settingElement = this.createSettingElement(category, key, setting);
            if (settingElement) {
                fragment.appendChild(settingElement);
            }
        }
        return fragment;
    }

    createSettingElement(category, key, setting) {
        const formGroup = document.createElement('div');
        formGroup.className = 'form-group';

        // Extract value and metadata
        const value = setting.value !== undefined ? setting.value : setting;
        const description = setting.description || '';
        const requiresRestart = setting.requires_restart || false;
        const valueType = setting.value_type || typeof value;

        // Create label
        const label = document.createElement('label');
        label.className = 'form-label';
        label.setAttribute('for', `${category}-${key}`);
        label.textContent = key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());

        if (requiresRestart) {
            const restartBadge = document.createElement('span');
            restartBadge.className = 'badge badge-warning';
            restartBadge.textContent = 'Requires Restart';
            restartBadge.style.marginLeft = '8px';
            label.appendChild(restartBadge);
        }

        // Create input based on type
        let input;
        if (valueType === 'bool' || typeof value === 'boolean') {
            const wrapper = document.createElement('div');
            wrapper.className = 'checkbox-wrapper';

            input = document.createElement('input');
            input.type = 'checkbox';
            input.checked = value;
            input.className = 'form-checkbox';
            input.id = `${category}-${key}`;

            const checkboxLabel = document.createElement('label');
            checkboxLabel.setAttribute('for', `${category}-${key}`);
            checkboxLabel.className = 'checkbox-label';
            checkboxLabel.textContent = description || 'Enable';

            wrapper.appendChild(input);
            wrapper.appendChild(checkboxLabel);
            formGroup.appendChild(label);
            formGroup.appendChild(wrapper);
        } else {
            if (valueType === 'int' || valueType === 'float' || typeof value === 'number') {
                input = document.createElement('input');
                input.type = 'number';
                input.step = valueType === 'float' ? '0.01' : '1';
                input.value = value;
                input.className = 'form-control';
            } else if (valueType === 'string' || typeof value === 'string') {
                input = document.createElement('input');
                input.type = 'text';
                input.value = value;
                input.className = 'form-control';
            } else if (valueType === 'json') {
                input = document.createElement('textarea');
                input.value = typeof value === 'string' ? value : JSON.stringify(value, null, 2);
                input.className = 'form-control';
                input.rows = 4;
            } else {
                // Fallback for unknown types
                input = document.createElement('textarea');
                input.value = JSON.stringify(value, null, 2);
                input.className = 'form-control';
                input.rows = 4;
                input.readOnly = true;
            }

            input.id = `${category}-${key}`;

            formGroup.appendChild(label);
            formGroup.appendChild(input);
        }

        input.dataset.category = category;
        input.dataset.key = key;
        input.dataset.valueType = valueType;

        // Add description as help text
        if (description && input.type !== 'checkbox') {
            const helpText = document.createElement('small');
            helpText.className = 'form-text text-muted';
            helpText.textContent = description;
            formGroup.appendChild(helpText);
        }

        return formGroup;
    }

    async saveAllSettings() {
        showToast('info', 'Saving all settings...');
        let allSucceeded = true;

        for (const category in this.settings) {
            const container = document.getElementById(`${category}-settings-form`);
            if (!container) continue;

            const updates = {};
            const inputs = container.querySelectorAll('[data-key]');

            inputs.forEach(input => {
                const key = input.dataset.key;
                const valueType = input.dataset.valueType;

                let value;
                if (input.type === 'checkbox') {
                    value = input.checked;
                } else if (input.type === 'number') {
                    value = parseFloat(input.value);
                } else if (input.tagName === 'TEXTAREA' && input.readOnly) {
                    // Skip read-only textareas
                    return;
                } else if (valueType === 'json') {
                    try {
                        value = JSON.parse(input.value);
                    } catch (e) {
                        value = input.value;
                    }
                } else {
                    value = input.value;
                }

                // Compare with initial value (handle nested structure)
                const initialValue = this.initialSettings[category]?.[key]?.value !== undefined
                    ? this.initialSettings[category][key].value
                    : this.initialSettings[category]?.[key];

                // Only include changed values
                if (initialValue !== value) {
                    updates[key] = value;
                }
            });

            if (Object.keys(updates).length > 0) {
                const success = await this.sendUpdateRequest(category, updates);
                if (!success) {
                    allSucceeded = false;
                }
            }
        }

        if (allSucceeded) {
            showToast('success', 'All changed settings saved successfully!');
            await this.loadSettings(); // Reload to confirm changes
        } else {
            showToast('error', 'One or more settings failed to save. Please review the form.');
        }
    }

    async sendUpdateRequest(category, updates) {
        try {
            const response = await apiPost('/api/settings/update', {
                config_type: category,
                updates: updates,
            });

            if (response.success) {
                return true;
            } else {
                showToast('error', `Failed to update ${category}: ${response.error}`);
                return false;
            }
        } catch (error) {
            showToast('error', `Error saving ${category}: ${error.message}`);
            return false;
        }
    }
}

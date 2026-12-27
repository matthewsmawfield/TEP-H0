#!/usr/bin/env node
const fs = require('fs');
const path = require('path');

function decodeEntities(text) {
        const named = {
            amp: '&', lt: '<', gt: '>', quot: '"', apos: "'",
            nbsp: ' ', thinsp: ' ', ensp: ' ', emsp: ' ',
            mdash: '—', ndash: '–', minus: '−',
            lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”',
            sbquo: '‚', bdquo: '„', hellip: '…', sect: '§', deg: '°',
            bull: '•', middot: '·', dagger: '†', Dagger: '‡', permil: '‰',
            plusmn: '±', times: '×', divide: '÷',
            ne: '≠', le: '≤', ge: '≥', sim: '∼', approx: '≈', asymp: '≈', equiv: '≡',
            prop: '∝', varpi: 'ϖ', gg: '≫', ll: '≪', gsim: '≳', lsim: '≲',
            infin: '∞', radic: '√', sup1: '¹', sup2: '²', sup3: '³',
            prime: '′', Prime: '″', sum: '∑', prod: '∏', part: '∂', nabla: '∇',
            int: '∫', forall: '∀', exist: '∃', empty: '∅', isin: '∈', notin: '∉',
            perp: '⊥', oplus: '⊕', otimes: '⊗', Box: '□',
            sup: '⊃', sub: '⊂', supe: '⊇', sube: '⊆', cap: '∩', cup: '∪',
            wedge: '∧', vee: '∨', odot: '⊙', sdot: '⋅', circ: '∘', ell: 'ℓ',
            hbar: 'ħ', micro: 'µ', pm: '±', oint: '∮', Oscr: '𝒪',
            rarr: '→', larr: '←', harr: '↔', rArr: '⇒', lArr: '⇐', hArr: '⇔',
            alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', zeta: 'ζ',
            eta: 'η', theta: 'θ', iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ',
            nu: 'ν', xi: 'ξ', pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ',
            upsilon: 'υ', phi: 'φ', chi: 'χ', psi: 'ψ', omega: 'ω',
            Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ',
            Pi: 'Π', Sigma: 'Σ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
            vartheta: 'ϑ', thetasym: 'ϑ', varphi: 'ϕ',
            aacute: 'á', Aacute: 'Á', agrave: 'à', Agrave: 'À', acirc: 'â', Acirc: 'Â', auml: 'ä', Auml: 'Ä', atilde: 'ã', Atilde: 'Ã', aring: 'å', Aring: 'Å',
            eacute: 'é', Eacute: 'É', egrave: 'è', Egrave: 'È', ecirc: 'ê', Ecirc: 'Ê', euml: 'ë', Euml: 'Ë',
            iacute: 'í', Iacute: 'Í', igrave: 'ì', Igrave: 'Ì', icirc: 'î', Icirc: 'Î', iuml: 'ï', Iuml: 'Ï',
            oacute: 'ó', Oacute: 'Ó', ograve: 'ò', Ograve: 'Ò', ocirc: 'ô', Ocirc: 'Ô', ouml: 'ö', Ouml: 'Ö', otilde: 'õ', Otilde: 'Õ',
            uacute: 'ú', Uacute: 'Ú', ugrave: 'ù', Ugrave: 'Ù', ucirc: 'û', Ucirc: 'Û', uuml: 'ü', Uuml: 'Ü',
            yacute: 'ý', Yacute: 'Ý', yuml: 'ÿ',
            ccedil: 'ç', Ccedil: 'Ç', ntilde: 'ñ', Ntilde: 'Ñ', nacute: 'ń', Nacute: 'Ń',
            scaron: 'š', Scaron: 'Š', ccaron: 'č', Ccaron: 'Č', rcaron: 'ř', Rcaron: 'Ř', zcaron: 'ž', Zcaron: 'Ž',
            oslash: 'ø', Oslash: 'Ø', aelig: 'æ', AElig: 'Æ', szlig: 'ß',
            check: '✔', cross: '✘'
        };
        return text
            .replace(/&([a-zA-Z]+);/g, (match, name) => named[name] !== undefined ? named[name] : match)
            .replace(/&#(\d+);/g, (match, num) => {
                try { return String.fromCodePoint(Number(num)); } catch(e) { return match; }
            })
            .replace(/&#x([0-9a-fA-F]+);/g, (match, hex) => {
                try { return String.fromCodePoint(parseInt(hex, 16)); } catch(e) { return match; }
            });
}


class HTMLToMarkdownConverter {
    constructor() { this.output = ''; }

    htmlToMarkdown(html) {
        const stripTags = (s) => {
            if (s == null) return '';
            return String(s)
                .replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, '')
                .replace(/<style\b[^<]*(?:(?!<\/style>)<[^<]*)*<\/style>/gi, '')
                // Only strip actual tags like <p>, </div>, <img ...>. Do NOT treat
                // literal '<' in math/text (e.g. '$R < 5$') as an HTML tag.
                .replace(/<\/?[A-Za-z][^>]*>/g, '')
                .replace(/\s+/g, ' ')
                .trim();
        };

        const escapePipes = (s) => String(s).replace(/\|/g, '\\|');

        const tableToMarkdown = (tableHtml) => {
            const rows = [];
            const trRe = /<tr[^>]*>([\s\S]*?)<\/tr>/gi;
            let tr;
            while ((tr = trRe.exec(tableHtml)) !== null) {
                const rowHtml = tr[1];
                const cells = [];
                const cellRe = /<(th|td)[^>]*>([\s\S]*?)<\/(th|td)>/gi;
                let cell;
                while ((cell = cellRe.exec(rowHtml)) !== null) {
                    const raw = stripTags(cell[2]);
                    cells.push(escapePipes(raw));
                }
                if (cells.length) rows.push(cells);
            }

            if (!rows.length) return stripTags(tableHtml);

            const header = rows[0];
            const colCount = header.length;
            const padRow = (r) => {
                const rr = r.slice(0, colCount);
                while (rr.length < colCount) rr.push('');
                return rr;
            };

            const headerRow = `| ${padRow(header).join(' | ')} |`;
            const sepRow = `| ${Array(colCount).fill('---').join(' | ')} |`;
            const bodyRows = rows.slice(1).map((r) => `| ${padRow(r).join(' | ')} |`);

            return `\n\n${[headerRow, sepRow, ...bodyRows].join('\n')}\n\n`;
        };

        // Preformatted/code blocks (index-only markers; restored after cleanup)
        const codeBlocks = [];
        html = html.replace(/<pre[^>]*>([\s\S]*?)<\/pre>/gi, (match, content) => {
            const inner = String(content).replace(/<[^>]+>/g, '')
                .replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>')
                .replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&nbsp;/g, ' ')
                .replace(/\n+$/g, '');
            codeBlocks.push(inner);
            return `\n\n@@CODE_BLOCK_${codeBlocks.length - 1}@@\n\n`;
        });

        html = html.replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, '');
        html = html.replace(/<style\b[^<]*(?:(?!<\/style>)<[^<]*)*<\/style>/gi, '');
        html = html.replace(/<!--[\s\S]*?-->/g, '');

        // Tables (convert before other tag stripping)
        html = html.replace(/<table[^>]*>[\s\S]*?<\/table>/gi, (m) => tableToMarkdown(m));

        // Images
        html = html.replace(/<img[^>]*src=["']([^"']+)["'][^>]*alt=["']([^"']*)["'][^>]*>/gi, '![$2]($1)');
        html = html.replace(/<img[^>]*alt=["']([^"']*)["'][^>]*src=["']([^"']+)["'][^>]*>/gi, '![$1]($2)');
        html = html.replace(/<img[^>]*src=["']([^"']+)["'][^>]*>/gi, '![]($1)');

        // Section boundaries (static build uses <section>, older versions used <div>)
        // Do not emit headings here: components already contain their own <h2>/<h3>
        // and emitting wrappers causes duplicated headings in the generated Markdown.
        html = html.replace(/<section[^>]*class=["']manuscript-section[^"']*["'][^>]*data-section=["']([^"']*)["'][^>]*>/gi, '\n\n');
        html = html.replace(/<div[^>]*class=["']manuscript-section[^"']*["'][^>]*data-section=["']([^"']*)["'][^>]*>/gi, '\n\n');

        html = html.replace(/<div[^>]*id=["']code-availability["'][^>]*>/gi, '\n\n');
        html = html.replace(/<div[^>]*class=["']key-finding[^"']*["'][^>]*>/gi, '\n\n');
        html = html.replace(/<h1[^>]*>([\s\S]*?)<\/h1>/gi, '\n# $1\n\n');
        html = html.replace(/<h2[^>]*>([\s\S]*?)<\/h2>/gi, '\n## $1\n\n');
        html = html.replace(/<h3[^>]*>([\s\S]*?)<\/h3>/gi, '\n### $1\n\n');
        html = html.replace(/<h4[^>]*>([\s\S]*?)<\/h4>/gi, '\n#### $1\n\n');
        html = html.replace(/<h5[^>]*>([\s\S]*?)<\/h5>/gi, '\n##### $1\n\n');
        html = html.replace(/<h6[^>]*>([\s\S]*?)<\/h6>/gi, '\n###### $1\n\n');
        // Paragraphs - trim content to remove indentation from HTML formatting
        html = html.replace(/<p\b[^>]*>([\s\S]*?)<\/p>/gi, (match, content) => {
            const trimmed = content.replace(/^\s+/gm, '').replace(/\s+$/gm, '').trim();
            return trimmed ? trimmed + '\n\n' : '';
        });
        html = html.replace(/<a[^>]*href=["']([^"']*)["'][^>]*>(.*?)<\/a>/gi, '[$2]($1)');
        html = html.replace(/<(strong|b)[^>]*>(.*?)<\/(strong|b)>/gi, '**$2**');
        html = html.replace(/<(em|i)[^>]*>(.*?)<\/(em|i)>/gi, '*$2*');
        html = html.replace(/<li[^>]*>(.*?)<\/li>/gi, (match, content) => {
            const trimmed = content.replace(/^\s+/gm, '').replace(/\s+$/gm, '').trim();
            return '- ' + trimmed + '\n';
        });
        html = html.replace(/<sub[^>]*>(.*?)<\/sub>/gi, '<sub>$1</sub>');
        html = html.replace(/<sup[^>]*>(.*?)<\/sup>/gi, '<sup>$1</sup>');
        html = html.replace(/<\/?(?!sub|sup)[A-Za-z][^>]*>/g, '');
        // Clean up: remove indentation from lines, collapse multiple blank lines
        html = html.replace(/^[ \t]+/gm, '');
        html = html.replace(/@@CODE_BLOCK_(\d+)@@/g, (match, idx) => `\n\n\`\`\`\n${codeBlocks[idx]}\n\`\`\`\n\n`);
        return html.replace(/\n{3,}/g, '\n\n').trim();
    }

    async convertSiteToMarkdown() {
        console.log('🔄 Converting HTML site to markdown (TEP-H0)...');
        try {
            const htmlPath = path.join(__dirname, 'dist', 'index.html');
            if (!fs.existsSync(htmlPath)) throw new Error('Built HTML file not found.');
            const html = fs.readFileSync(htmlPath, 'utf8');
            const mainMatch = html.match(/<div[^>]*id=["']manuscript-content["'][^>]*>([\s\S]*?)<\/main>/i);
            if (!mainMatch) throw new Error('Could not find manuscript content.');
            
            const manifestPath = path.join(__dirname, 'manifest.json');
            const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
            const formattedDate = manifest.last_updated || manifest.date || '1 October 2026';
            const firstPublished = manifest.first_published || '11 January 2026';
            const header = `# The Cepheid Bias: Resolving the Hubble Tension
**Matthew Lukin Smawfield**  
Version: ${manifest.version}
First published: ${firstPublished} · Last updated: ${formattedDate}  
DOI: 10.5281/zenodo.18209702

---

`;
            const markdown = header + decodeEntities(this.htmlToMarkdown(mainMatch[1]));
            const versionInfo = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'VERSION.json'), 'utf8'));
            const version = versionInfo.version;
            const outputPath = path.join(__dirname, '..', `E11-TEP-H0-v${version}-KingstonUponHull.md`);
            fs.writeFileSync(outputPath, markdown, 'utf8');
            console.log(`✅ Markdown saved to: ${outputPath}`);

            // Keep the shared collection archive (../manuscripts/) in sync
            try {
                const sharedArchiveDir = path.join(__dirname, '..', '..', 'manuscripts');
                if (fs.existsSync(sharedArchiveDir)) {
                    const archiveName = path.basename(outputPath);
                    const paperPrefix = archiveName.split('-')[0];
                    for (const staleFile of fs.readdirSync(sharedArchiveDir)) {
                        if (staleFile !== archiveName && staleFile.endsWith('.md') && staleFile.startsWith(`${paperPrefix}-TEP`)) {
                            fs.rmSync(path.join(sharedArchiveDir, staleFile));
                        }
                    }
                    fs.copyFileSync(outputPath, path.join(sharedArchiveDir, archiveName));
                    console.log(`📄 Copied to shared archive: manuscripts/${archiveName}`);
                }
            } catch (archiveError) {
                console.warn(`⚠️  Could not update shared manuscripts archive: ${archiveError.message}`);
            }
        } catch (error) {
            console.error('❌ Markdown conversion failed:', error.message);
        }
    }
}

if (require.main === module) { const c = new HTMLToMarkdownConverter(); c.convertSiteToMarkdown(); }
module.exports = { HTMLToMarkdownConverter };
